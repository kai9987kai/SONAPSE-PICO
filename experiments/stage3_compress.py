"""P07/P09/P10: pruning (random/magnitude/causal x 25/50%) +/- recovery FT, PTQ INT8/INT4, QAT INT4.
Every candidate is EXPORTED to .pico and evaluated by the NumPy runtime from disk (validation seeds).
Usage: python stage3_compress.py <student_ckpt> <tag>"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, "src")
from sonapse_pico.models import build
from sonapse_pico.env import VAL0
from sonapse_pico.compress import prune, add_qat, strip_qat
from sonapse_pico.train import train
from sonapse_pico.fmt import export
from sonapse_pico.runtime import PicoAgent
from sonapse_pico.data import rollout
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
C = "experiments/cache"
ck, tag = sys.argv[1], sys.argv[2]
d = torch.load(ck); base = build(d["cfg"]); base.load_state_dict(d["state"]); base.eval()
dT = torch.load(f"{C}/teacher_A.pt"); T = build(dT["cfg"]); T.load_state_dict(dT["state"]); T.eval()
tr, da = np.load(f"{C}/expert_train.npz"), np.load(f"{C}/dagger_A.npz")
X, Y = np.concatenate([tr["X"], da["X"]]), np.concatenate([tr["Y"], da["Y"]])
Xc, Yc = X[:400], Y[:400]  # calibration subset (TRAIN split only)
NV = int(os.environ.get("NVAL", 300))
os.makedirs(f"exports/candidates/{tag}", exist_ok=True)
out = []


def evaluate(m, name, bits, **meta):
    p = f"exports/candidates/{tag}/{name}_b{bits}.pico"
    info = export(m.eval(), p, bits=bits, meta={"tag": tag, "name": name})
    ag = PicoAgent(p)
    r = rollout(ag.step, range(VAL0, VAL0 + NV), reset=ag.reset)
    rec = {"tag": tag, "name": name, "bits": bits, "file_bytes": os.path.getsize(p), "hidden": m.hidden,
           "val_success": float(r["success"].mean()), "val_collected": float(r["collected_frac"].mean()), **meta}
    print(json.dumps(rec), flush=True); out.append(rec)
    return rec


def copy(m):
    n = build(m.config()); n.load_state_dict(m.state_dict()); return n

for b in (32, 16, 8, 4):
    evaluate(base, "base", b, phase="ptq")
q = add_qat(copy(base), 4)
train(q, X, Y, epochs=4, lr=5e-4, seed=7, teacher=T, w_kd=1.0)
evaluate(strip_qat(q), "base_qat4", 4, phase="qat")
if base.kind == "gru" and os.environ.get("PRUNE", "1") == "1":
    for frac in (0.25, 0.5):
        for meth in ("random", "magnitude", "causal"):
            t0 = time.time()
            small, _ = prune(base, frac, meth, Xc, Yc)
            evaluate(small, f"prune{int(frac*100)}_{meth}", 8, phase="prune_noft", method=meth, frac=frac, imp_sec=time.time() - t0)
            ft = copy(small)
            train(ft, X, Y, epochs=4, lr=1e-3, seed=7, teacher=T, w_kd=1.0)
            evaluate(ft, f"prune{int(frac*100)}_{meth}_ft", 8, phase="prune_ft", method=meth, frac=frac)
            if meth == "causal":
                torch.save({"cfg": ft.config(), "state": ft.state_dict()}, f"{C}/students/{tag}_p{int(frac*100)}causal_ft.pt")
with open(f"reports/raw/compress_{tag}.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
