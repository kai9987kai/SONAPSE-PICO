"""P02-P06: small-student ablation ladder at fixed data budget. Selection metric = validation success.
Arms: A supervised | B +output KD | C +Procrustes hidden KD | C_shuf shuffled-pair control | C_learn learned-projection control.
Student families: GRU(h) and Connectome(regions x size). Usage: python stage2_kd_ladder.py <family> <size> <seeds>"""
import sys, json, time, os, numpy as np, torch
sys.path.insert(0, "src")
from sonapse_pico.models import build, GRUPolicy, ConnectomePolicy, n_params
from sonapse_pico.env import VAL0, obs_dim
from sonapse_pico.train import train, action_acc
from sonapse_pico.data import rollout, torch_stepper
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
C = "experiments/cache"
fam, size, nseed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
arms = sys.argv[4].split(",") if len(sys.argv) > 4 else ["A", "B", "C", "C_shuf", "C_learn"]
EP = int(os.environ.get("EPOCHS", 15))
d = torch.load(f"{C}/teacher_A.pt"); T = build(d["cfg"]); T.load_state_dict(d["state"]); T.eval()
for p in T.parameters(): p.requires_grad_(False)
tr, da, va = np.load(f"{C}/expert_train.npz"), np.load(f"{C}/dagger_A.npz"), np.load(f"{C}/expert_val.npz")
X, Y = np.concatenate([tr["X"], da["X"]]), np.concatenate([tr["Y"], da["Y"]])
Xv, Yv = va["X"], va["Y"]
D = obs_dim()
mk = (lambda: GRUPolicy(D, size)) if fam == "gru" else (lambda: ConnectomePolicy(D, 4, size))
cfgs = {"A": {}, "B": dict(w_kd=1.0), "C": dict(w_kd=1.0, hidden_mode="procrustes", w_hid=1.0),
        "C_shuf": dict(w_kd=1.0, hidden_mode="shuffled", w_hid=1.0), "C_learn": dict(w_kd=1.0, hidden_mode="learned", w_hid=1.0)}
out = []
os.makedirs(f"{C}/students", exist_ok=True)
for arm in arms:
    for s in range(nseed):
        t0 = time.time()
        m = mk()
        torch.manual_seed(100 + s)
        kw = dict(cfgs[arm])
        if kw.get("hidden_mode"):  # warm start 3 epochs supervised+KD so student states have task structure
            train(m, X, Y, epochs=3, seed=100 + s, teacher=T, w_kd=1.0)
        train(m, X, Y, epochs=EP, seed=100 + s, teacher=T if arm != "A" else None, **kw)
        m.eval()
        step, reset = torch_stepper(m)
        r = rollout(step, range(VAL0, VAL0 + 300), reset=reset)
        rec = {"family": fam, "size": size, "arm": arm, "seed": s, "params": n_params(m), "val_success": float(r["success"].mean()),
               "val_collected": float(r["collected_frac"].mean()), "val_acc": action_acc(m, Xv, Yv), "sec": time.time() - t0}
        print(json.dumps(rec), flush=True)
        out.append(rec)
        torch.save({"cfg": m.config(), "state": m.state_dict(), "rec": rec}, f"{C}/students/{fam}{size}_{arm}_s{s}.pt")
os.makedirs("reports/raw", exist_ok=True)
with open(f"reports/raw/ladder_{fam}{size}_{'-'.join(arms)}.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
