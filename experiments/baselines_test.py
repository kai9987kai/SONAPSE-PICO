"""Algorithmic baselines + teacher on the SAME locked test seeds/conditions as stage4."""
import sys, json, numpy as np, torch
sys.path.insert(0, "src")
from sonapse_pico.env import GridWorld, TEST0
from sonapse_pico.experts import MapperExpert, OracleBFS
from sonapse_pico.models import build
from sonapse_pico.data import rollout, torch_stepper, wilson
conds = {"test": (TEST0, 1000, {}), "test_noise05": (TEST0 + 100_000, 500, {"noise": 0.05}),
         "test_big15_res6_t90": (TEST0 + 200_000, 500, {"size": 15, "n_res": 6, "max_steps": 90}),
         "test_dense_walls": (TEST0 + 300_000, 500, {"wall_p": 0.28})}
out = {}
for c, (b, n, kw) in conds.items():
    r = {}
    for name in ("mapper_expert", "oracle_bfs_privileged"):
        s = []
        for sd in range(b, b + n):
            e = GridWorld(sd, **kw)
            if name == "mapper_expert":
                m = MapperExpert(view=e.view, seed=sd)
                while not e.done:
                    m.observe(e.obs()); a = m.act(); m.commit(a); e.step(a)
            else:
                o = OracleBFS()
                while not e.done: e.step(o.act(e))
            s.append(e.success)
        r[name] = float(np.mean(s))
    d = torch.load("experiments/cache/teacher_A.pt"); T = build(d["cfg"]); T.load_state_dict(d["state"]); T.eval()
    st, rs = torch_stepper(T); r["teacher_A_gru256_fp32"] = float(rollout(st, range(b, b + n), kw, reset=rs)["success"].mean())
    r["n"] = n; out[c] = r; print(c, r, flush=True)
json.dump(out, open("reports/baselines_test.json", "w"), indent=1)
