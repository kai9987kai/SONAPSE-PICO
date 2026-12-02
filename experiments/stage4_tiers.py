"""P14/P16: pick per-tier model BY VALIDATION ONLY (rule fixed before test access: max val_success among
candidates whose model.pico + manifest.json <= tier bytes; tie -> fewer bytes), write package,
then evaluate the locked package on TEST in a clean isolated process (no torch, sockets disabled,
cwd = empty temp dir, only runtime/env sources copied)."""
import sys, os, json, glob, shutil, hashlib, subprocess, tempfile, platform
sys.path.insert(0, "src")
import numpy as np
from sonapse_pico.runtime import load
TIERS = {"pico-1": 1_000_000, "pico-3": 3_000_000, "pico-5": 5_000_000}
recs = [json.loads(l) for f in glob.glob("reports/raw/compress_*.jsonl") for l in open(f)]
for r in recs:
    r["path"] = f"exports/candidates/{r['tag']}/{r['name']}_b{r['bits']}.pico"
recs = [r for r in recs if os.path.exists(r["path"])]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
summary = {}
for tier, cap in TIERS.items():
    ok = [r for r in recs if r["file_bytes"] + 4000 <= cap]
    best = sorted(ok, key=lambda r: (-r["val_success"], r["file_bytes"]))[0]
    d = f"exports/{tier}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    shutil.copy(best["path"], f"{d}/model.pico")
    hdr, _ = load(f"{d}/model.pico")
    man = {"tier": tier, "budget_bytes": cap, "format": "pico v1", "runtime": "sonapse_pico.runtime v0.1.0 (NumPy)",
           "architecture": hdr["model"], "precision": sorted({t["dtype"] for t in hdr["tensors"]}),
           "tensors": [{k: t[k] for k in ("name", "dtype", "shape", "nbytes")} | {"scale_bytes": t.get("scale", {}).get("nbytes", 0)} for t in hdr["tensors"]],
           "model_sha256": sha(f"{d}/model.pico"), "model_bytes": os.path.getsize(f"{d}/model.pico"),
           "selection": {k: best[k] for k in ("tag", "name", "bits", "val_success")} | {"rule": "max validation success under budget"},
           "lineage": "teacher_A GRU256 (DAgger on MapperExpert labels) -> student training/compression; see reports/",
           "limitations": "Single synthetic grid task (13x13, 5 resources, 60 steps, 5x5 egocentric view). No language capability. Weights dequantized to float32 at load (storage INT, compute FP32).",
           "total_bytes": None}
    for _ in range(3):  # manifest counts itself
        man["total_bytes"] = man["model_bytes"] + len(json.dumps(man, indent=1).encode())
    json.dump(man, open(f"{d}/manifest.json", "w"), indent=1)
    total = sum(os.path.getsize(f"{d}/{f}") for f in os.listdir(d))
    assert total <= cap, f"{tier} over budget"
    # clean process
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("runtime.py", "env.py", "standalone_eval.py"):
            shutil.copy(f"src/sonapse_pico/{f}", tmp)
        shutil.copy(f"{d}/model.pico", tmp)
        env = {k: v for k, v in os.environ.items() if k in ("SYSTEMROOT", "PATH", "TEMP", "TMP")}
        p = subprocess.run([sys.executable, "-I", f"{tmp}/standalone_eval.py", f"{tmp}/model.pico", "1000"],
                           cwd=tmp, env=env, capture_output=True, text=True, timeout=3600)
        if p.returncode: raise SystemExit(p.stderr)
        res = json.loads(p.stdout.strip().splitlines()[-1])
    summary[tier] = {"package_bytes_measured": total, "budget": cap, "selected": man["selection"], "arch": hdr["model"],
                     "precision": man["precision"], "sha256": man["model_sha256"], "standalone": res}
    print(tier, json.dumps(summary[tier]), flush=True)
rt = sum(os.path.getsize(f"src/sonapse_pico/{f}") for f in ("runtime.py",))
import numpy
npdir = os.path.dirname(numpy.__file__)
npb = sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(npdir) for f in fs)
summary["runtime_accounting"] = {"runtime_py_bytes": rt, "numpy_installed_bytes": npb, "python": platform.python_version(),
                                 "platform": platform.platform(), "note": "Python interpreter itself not counted; full app > 5 MB once NumPy is included."}
json.dump(summary, open("reports/p14_tiers.json", "w"), indent=1)
