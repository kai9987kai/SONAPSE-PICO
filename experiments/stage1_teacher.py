"""Stage 1: expert data + DAgger, train teacher GRU(256) x2 seeds (A,B) and cache data. Training-only artifacts."""
import sys, time, json, numpy as np, torch, os
sys.path.insert(0, "src")
from sonapse_pico.env import TRAIN0, VAL0, obs_dim
from sonapse_pico.data import expert_dataset, rollout, torch_stepper, wilson
from sonapse_pico.models import GRUPolicy
from sonapse_pico.train import train, action_acc
torch.set_num_threads(8)
C = "experiments/cache"; os.makedirs(C, exist_ok=True)
N_TRAIN, N_DAGGER, N_VAL = int(sys.argv[1]) if len(sys.argv) > 1 else 3000, 1500, 300
t0 = time.time()
X, Y = expert_dataset(range(TRAIN0, TRAIN0 + N_TRAIN))
Xv, Yv = expert_dataset(range(VAL0, VAL0 + N_VAL))
print("data", X.shape, time.time() - t0, flush=True)
D = obs_dim()
res = {}
for name, seed in [("A", 0), ("B", 1)]:
    m = GRUPolicy(D, 256)
    train(m, X, Y, epochs=20, seed=seed, Xv=Xv, Yv=Yv, log=lambda r: print(name, r, flush=True))
    # one bounded DAgger round (beta=0.5), fresh disjoint train seeds
    Xd, Yd = expert_dataset(range(TRAIN0 + 500_000 + 10_000 * seed, TRAIN0 + 500_000 + 10_000 * seed + N_DAGGER), student=m, beta=0.5, rng_seed=seed)
    np.savez_compressed(f"{C}/dagger_{name}.npz", X=Xd, Y=Yd)
    Xa, Ya = np.concatenate([X, Xd]), np.concatenate([Y, Yd])
    train(m, Xa, Ya, epochs=15, lr=1e-3, seed=seed, Xv=Xv, Yv=Yv, log=lambda r: print(name, "dagger", r, flush=True))
    step, reset = torch_stepper(m.eval())
    r = rollout(step, range(VAL0, VAL0 + N_VAL), reset=reset)
    p = r["success"].mean()
    res[name] = {"val_success": p, "ci": wilson(p, N_VAL), "val_acc": action_acc(m, Xv, Yv), "steps": r["steps"].mean()}
    print(name, res[name], time.time() - t0, flush=True)
    torch.save({"cfg": m.config(), "state": m.state_dict()}, f"{C}/teacher_{name}.pt")
np.savez_compressed(f"{C}/expert_train.npz", X=X, Y=Y)
np.savez_compressed(f"{C}/expert_val.npz", X=Xv, Y=Yv)
json.dump(res, open("reports/stage1_teachers.json", "w"), indent=1)
