"""Local GUI server (stdlib http.server).  python -m sonapse_pico.viewer [--port 5185]
- Watch mode: episodes computed live by the standalone NumPy runtime from exported .pico files.
- Live learning mode (opt-in, needs torch): continues training a chosen .pico after export with bounded
  DAgger rounds (student acts, non-privileged expert labels) + replay of original training data, evaluates on
  VALIDATION seeds only, and saves each round as a budget-checked snapshot in exports/live/."""
import json, os, glob, threading, time, argparse, traceback, copy
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
from .runtime import PicoAgent, load
from .env import GridWorld, TEST0, VAL0, TRAIN0

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "exports")
STATIC = os.path.join(os.path.dirname(__file__), "static")
BUDGETS = {"pico-1": 1_000_000, "pico-3": 3_000_000, "pico-5": 5_000_000}


def list_models():
    out = []
    for p in sorted(glob.glob(os.path.join(EXP, "**", "*.pico"), recursive=True)):
        rel = os.path.relpath(p, EXP).replace("\\", "/")
        try:
            hdr, _ = load(p)
            out.append({"path": rel, "bytes": os.path.getsize(p), "model": hdr["model"],
                        "dtypes": sorted({t["dtype"] for t in hdr["tensors"]}), "meta": hdr.get("meta", {})})
        except Exception as e:
            out.append({"path": rel, "error": str(e)})
    return out


def safe_path(rel):
    p = os.path.abspath(os.path.join(EXP, rel))
    if not p.startswith(EXP + os.sep) or not p.endswith(".pico") or not os.path.isfile(p):
        raise ValueError("invalid model path")
    return p


def run_episode(rel, seed, split, noise, size, n_res, max_steps, wall_p):
    p = safe_path(rel)
    ag = PicoAgent(p); ag.reset(1)
    base = {"test": TEST0, "val": VAL0}[split]
    kw = dict(noise=noise, size=size, n_res=n_res, max_steps=max_steps, wall_p=wall_p)
    e = GridWorld(base + seed, **kw)
    frames = []
    def snap(a=None, probs=None, h=None):
        frames.append({"pos": list(map(int, e.pos)), "res": [list(map(int, r)) for r in e.res], "t": e.t,
                       "collected": e.collected, "action": a, "probs": probs, "h": h})
    snap()
    while not e.done:
        a = int(ag.step(e.obs())[0])
        lg = ag.logits[0]; pr = np.exp(lg - lg.max()); pr /= pr.sum()
        h = ag.h[0]
        idx = np.linspace(0, len(h) - 1, min(96, len(h))).astype(int)
        e.step(a)
        snap(a, [round(float(x), 3) for x in pr], [round(float(x), 2) for x in h[idx]])
    return {"walls": e.walls.astype(int).tolist(), "frames": frames, "success": bool(e.success),
            "hidden_units": int(len(ag.h[0])), "kind": ag.kind, "bytes": os.path.getsize(p),
            "source": "live: computed now by NumPy runtime from exported file"}


class Learner:
    def __init__(self):
        self.lock = threading.Lock(); self.thread = None; self.stop_flag = False
        self.state = {"running": False, "history": [], "log": [], "base": None}

    def logm(self, s):
        with self.lock:
            self.state["log"] = (self.state["log"] + [time.strftime("%H:%M:%S ") + s])[-60:]

    def start(self, rel, rounds, eps_per_round, epochs, lr, n_val):
        if self.thread and self.thread.is_alive():
            raise RuntimeError("already running")
        self.stop_flag = False
        with self.lock:
            self.state = {"running": True, "history": [], "log": [], "base": rel}
        self.thread = threading.Thread(target=self._run, args=(rel, rounds, eps_per_round, epochs, lr, n_val), daemon=True)
        self.thread.start()

    def _run(self, rel, rounds, eps_per_round, epochs, lr, n_val):
        try:
            import torch
            from .fmt import from_pico, export
            from .data import expert_dataset, rollout
            from .train import train
            torch.set_num_threads(4)
            src = safe_path(rel)
            m, bits = from_pico(src)
            cap = next((v for k, v in BUDGETS.items() if f"{k}/" in rel), 5_000_000)
            cache = os.path.join(ROOT, "experiments", "cache", "expert_train.npz")
            RX, RY = (np.load(cache)["X"], np.load(cache)["Y"]) if os.path.exists(cache) else expert_dataset(range(TRAIN0, TRAIN0 + 300))
            self.logm(f"loaded {rel} ({bits}-bit export -> fp32 trainable); replay pool {len(RX)} episodes; budget {cap} B")
            def val(model_path):
                ag = PicoAgent(model_path)
                r = rollout(ag.step, range(VAL0, VAL0 + n_val), reset=ag.reset)
                return float(r["success"].mean()), float(r["collected_frac"].mean())
            s0, c0 = val(src)
            with self.lock:
                self.state["history"].append({"round": 0, "val_success": s0, "val_collected": c0, "path": rel, "bytes": os.path.getsize(src)})
            self.logm(f"round 0 (exported model): val success {s0:.3f}")
            best_s, best_sd = s0, copy.deepcopy(m.state_dict())
            teacher = None
            tp = os.path.join(ROOT, "experiments", "cache", "teacher_A.pt")
            if os.path.exists(tp):  # training-only signal; never needed at inference
                from .models import build
                d = torch.load(tp); teacher = build(d["cfg"]); teacher.load_state_dict(d["state"]); teacher.eval()
                for p_ in teacher.parameters(): p_.requires_grad_(False)
                self.logm("teacher_A loaded for output KD (training only)")
            else:
                self.logm("no teacher cache found -> labels only")
            outdir = os.path.join(EXP, "live", time.strftime("%Y%m%d-%H%M%S"))
            os.makedirs(outdir, exist_ok=True)
            DX, DY = np.zeros((0,) + RX.shape[1:], np.float32), np.zeros((0, RY.shape[1]), np.int64)
            rng = np.random.default_rng(int(time.time()))
            for k in range(1, rounds + 1):
                if self.stop_flag: self.logm("stopped by user"); break
                seeds = range(TRAIN0 + 700_000 + k * 10_000, TRAIN0 + 700_000 + k * 10_000 + eps_per_round)
                m.eval()
                Xd, Yd = expert_dataset(seeds, student=m, beta=0.0, rng_seed=k)
                DX, DY = np.concatenate([DX, Xd]), np.concatenate([DY, Yd])
                rp = rng.choice(len(RX), min(len(RX), 2 * len(DX)), replace=False)
                X, Y = np.concatenate([DX, RX[rp]]), np.concatenate([DY, RY[rp]])
                self.logm(f"round {k}: collected {eps_per_round} on-policy episodes (expert-labelled); training on {len(X)} ({len(DX)} new + replay)")
                if bits in (4, 8):
                    from .compress import add_qat, strip_qat
                    if m.kind == "gru": add_qat(m, bits)
                train(m, X, Y, epochs=epochs, lr=lr, seed=k, teacher=teacher, w_kd=1.0 if teacher is not None else 0.0)
                if bits in (4, 8) and m.kind == "gru": strip_qat(m)
                p = os.path.join(outdir, f"round{k:02d}.pico")
                export(m.eval(), p, bits=bits, meta={"live_round": k, "base": rel})
                size = os.path.getsize(p)
                if size > cap:
                    os.remove(p); self.logm(f"round {k}: export {size} B exceeds budget {cap} B -> rejected"); break
                s, c = val(p)
                relp = os.path.relpath(p, EXP).replace("\\", "/")
                with self.lock:
                    self.state["history"].append({"round": k, "val_success": s, "val_collected": c, "path": relp, "bytes": size, "accepted": s >= best_s})
                if s >= best_s:
                    best_s, best_sd = s, copy.deepcopy(m.state_dict())
                    self.logm(f"round {k}: val success {s:.3f} (collected {c:.3f}) -> ACCEPTED, new best {relp}")
                else:
                    m.load_state_dict(best_sd)
                    self.logm(f"round {k}: val success {s:.3f} < best {best_s:.3f} -> REJECTED, reverted to best")
            self.logm(f"done: best val success {best_s:.3f} (started at {s0:.3f})")
        except Exception as e:
            self.logm("ERROR " + repr(e)); traceback.print_exc()
        finally:
            with self.lock:
                self.state["running"] = False

    def status(self):
        with self.lock:
            return json.loads(json.dumps(self.state))


LEARNER = Learner()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        try:
            if self.path in ("/", "/index.html"):
                return self._send(200, open(os.path.join(STATIC, "index.html"), "rb").read(), "text/html; charset=utf-8")
            if self.path == "/api/models":
                return self._send(200, list_models())
            if self.path == "/api/learn/status":
                return self._send(200, LEARNER.status())
            if self.path == "/api/reports":
                out = {}
                for f in ("p14_tiers.json", "p01_platos_key_analogue.json", "stage1_teachers.json"):
                    fp = os.path.join(ROOT, "reports", f)
                    if os.path.exists(fp): out[f] = json.load(open(fp))
                return self._send(200, out)
            if self.path.startswith("/api/inspect?"):
                rel = self.path.split("=", 1)[1]
                from urllib.parse import unquote
                hdr, _ = load(safe_path(unquote(rel)))
                return self._send(200, hdr)
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": str(e)})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 100_000: raise ValueError("body too large")
            q = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/episode":
                return self._send(200, run_episode(str(q["model"]), int(q.get("seed", 0)) % 1_000_000, q.get("split", "test"),
                                                   float(np.clip(q.get("noise", 0), 0, 0.5)), int(np.clip(q.get("size", 13), 7, 25)),
                                                   int(np.clip(q.get("n_res", 5), 1, 12)), int(np.clip(q.get("max_steps", 60), 10, 300)),
                                                   float(np.clip(q.get("wall_p", 0.18), 0, 0.35))))
            if self.path == "/api/learn/start":
                LEARNER.start(str(q["model"]), int(np.clip(q.get("rounds", 5), 1, 50)), int(np.clip(q.get("episodes", 200), 20, 2000)),
                              int(np.clip(q.get("epochs", 3), 1, 20)), float(np.clip(q.get("lr", 1e-4), 1e-5, 1e-2)), int(np.clip(q.get("n_val", 150), 20, 1000)))
                return self._send(200, {"ok": True})
            if self.path == "/api/learn/stop":
                LEARNER.stop_flag = True; return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=5185); a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"SONAPSE-PICO viewer on http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
