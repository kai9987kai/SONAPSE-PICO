"""SONAPSE-PICO CLI.  python -m sonapse_pico.cli <command> ...
  inspect <model.pico>                  byte-by-byte tensor breakdown + checksum
  infer   <model.pico> [--seed S]       run one episode with the NumPy runtime, print ASCII map
  evaluate <model.pico> [--n N]         clean-process standalone evaluation on locked TEST seeds
  smoke                                 tiny end-to-end: data -> train -> export INT4 -> reload -> episode"""
import argparse, json, os, sys, subprocess
import numpy as np


def cmd_inspect(a):
    from .runtime import load
    hdr, _ = load(a.path)
    size = os.path.getsize(a.path)
    print(f"{a.path}: {size} bytes, checksum OK, model={json.dumps(hdr['model'])}")
    tot = 0
    for t in hdr["tensors"]:
        s = t.get("scale", {}).get("nbytes", 0); tot += t["nbytes"] + s
        print(f"  {t['name']:8s} {t['dtype']:4s} {str(t['shape']):13s} data {t['nbytes']:9d}  scales {s:6d}")
    print(f"  tensors+scales {tot}  | header/padding/sha {size - tot}")


def cmd_infer(a):
    from .runtime import PicoAgent
    from .env import GridWorld, TEST0
    ag = PicoAgent(a.path); ag.reset(1)
    e = GridWorld(TEST0 + a.seed)
    while not e.done:
        e.step(int(ag.step(e.obs())[0]))
    g = np.where(e.walls, "#", ".").astype(object)
    for r in e.res: g[r] = "R"
    g[e.pos] = "A"
    print("\n".join("".join(row) for row in g))
    print(f"success={e.success} collected={e.collected}/{e.n_res} steps={e.t}")


def cmd_evaluate(a):
    here = os.path.dirname(os.path.abspath(__file__))
    p = subprocess.run([sys.executable, "-I", os.path.join(here, "standalone_eval.py"), a.path, str(a.n)], capture_output=True, text=True)
    if p.returncode:
        sys.exit(p.stderr)
    print(p.stdout)


def cmd_smoke(a):
    import torch, tempfile
    from .data import expert_dataset
    from .models import GRUPolicy
    from .train import train
    from .fmt import export
    from .runtime import PicoAgent
    from .data import rollout
    from .env import obs_dim, TRAIN0, VAL0
    X, Y = expert_dataset(range(TRAIN0, TRAIN0 + 64))
    m = GRUPolicy(obs_dim(), 16); train(m, X, Y, epochs=2)
    with tempfile.TemporaryDirectory() as d:
        info = export(m, f"{d}/m.pico", bits=4)
        ag = PicoAgent(f"{d}/m.pico")
        r = rollout(ag.step, range(VAL0, VAL0 + 8), reset=ag.reset)
    print(json.dumps({"smoke": "ok", "bytes": info["bytes"], "success": float(r["success"].mean())}))


def main(argv=None):
    p = argparse.ArgumentParser(prog="sonapse-pico"); sp = p.add_subparsers(dest="cmd", required=True)
    for n in ("inspect", "infer", "evaluate"):
        q = sp.add_parser(n); q.add_argument("path")
        if n == "infer": q.add_argument("--seed", type=int, default=0)
        if n == "evaluate": q.add_argument("--n", type=int, default=1000)
    sp.add_parser("smoke")
    a = p.parse_args(argv)
    try:
        {"inspect": cmd_inspect, "infer": cmd_infer, "evaluate": cmd_evaluate, "smoke": cmd_smoke}[a.cmd](a)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr); sys.exit(2)


if __name__ == "__main__":
    main()
