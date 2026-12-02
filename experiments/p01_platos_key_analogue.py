"""P01 — LABELLED ANALOGUE of Plato's Key (not a faithful LLM replication: no 1.5B-27B LLMs on this CPU).
Donor A and recipient B: two independently trained frozen GRU(256) policies (seeds 0/1).
Calibration: matched hidden states on training episodes (same inputs). Intervention at step t*:
recipient B is running episode Y; we overwrite B's hidden state with map(h_A) where A ran episode X,
then feed B the next observation of X and continue B on X. 'Transfer' = B's next action equals A's action,
restricted to cases where B's native (unswapped) state gives a different action. Also report task
continuation (collected fraction on X after swap). Layer = the only recurrent layer (no layer search).
Controls: self-swap (B's own state on X; reference ceiling), no intervention, random orthogonal, shuffled pairs,
ridge, learned linear (= least squares), Procrustes with 'norm' / 'lsq' / no scale, PCA-k Procrustes."""
import sys, json, numpy as np, torch
sys.path.insert(0, "src")
from sonapse_pico.models import build
from sonapse_pico.env import GridWorld, TRAIN0, TEST0
from sonapse_pico.align import ProcrustesMap, RidgeMap, RandomOrthoMap
from sonapse_pico.train import collect_hidden
from sonapse_pico.data import wilson
torch.set_num_threads(8)
C = "experiments/cache"
def ld(n):
    d = torch.load(f"{C}/teacher_{n}.pt"); m = build(d["cfg"]); m.load_state_dict(d["state"]); return m.eval()
A, B = ld("A"), ld("B")
tr = np.load(f"{C}/expert_train.npz"); Xc, Yc = tr["X"][:1500], tr["Y"][:1500]
mask = Yc >= 0
HA, HB = collect_hidden(A, Xc)[mask], collect_hidden(B, Xc)[mask]
print("calib pairs", len(HA))


class PCAProc:
    def __init__(s, k): s.k = k
    def fit(s, X, Y):
        s.mx = X.mean(0); U, S, Vt = np.linalg.svd(X - s.mx, full_matrices=False); s.P = Vt[:s.k]
        s.p = ProcrustesMap("norm").fit((X - s.mx) @ s.P.T, Y); return s
    def __call__(s, X): return s.p((np.asarray(X) - s.mx) @ s.P.T)

maps = {
    "procrustes_norm": ProcrustesMap("norm").fit(HA, HB),
    "procrustes_lsq": ProcrustesMap("lsq").fit(HA, HB),
    "procrustes_noscale": ProcrustesMap("none").fit(HA, HB),
    "random_ortho": RandomOrthoMap().fit(HA, HB),
    "shuffled_pairs": ProcrustesMap("norm").fit(HA, HB[np.random.default_rng(0).permutation(len(HB))]),
    "ridge": RidgeMap(1e-2).fit(HA, HB),
    "learned_linear": RidgeMap(1e-6).fit(HA, HB),
    "pca16_procrustes": PCAProc(16).fit(HA, HB),
    "pca64_procrustes": PCAProc(64).fit(HA, HB),
}
print({k: round(float(v.s), 3) for k, v in maps.items() if hasattr(v, "s")})


@torch.no_grad()
def run_to(model, seed, tstar):
    """Run model greedily on episode seed for tstar steps; return env, hidden, and next obs."""
    e = GridWorld(seed); h = None
    for t in range(tstar):
        lg, hs = model(torch.from_numpy(e.obs())[None, None], h); h = hs[:, -1]
        e.step(int(lg[0, 0].argmax()))
        if e.done: return None
    return e, h


@torch.no_grad()
def continue_B(e, h):
    while not e.done:
        lg, hs = B(torch.from_numpy(e.obs())[None, None], h); h = hs[:, -1]
        e.step(int(lg[0, 0].argmax()))
    return e.collected / e.n_res


rng = np.random.default_rng(123)
arms = ["self_swap", "none"] + list(maps)
res = {a: {"flip": [], "cont": []} for a in arms}
n_ep = 0
for i in range(400):
    sx, sy = TEST0 + 50_000 + i, TEST0 + 60_000 + i
    tstar = int(rng.integers(8, 25))
    ax = run_to(A, sx, tstar); bx = run_to(B, sx, tstar); by = run_to(B, sy, tstar)
    if ax is None or bx is None or by is None: continue
    eA, hA = ax; _, hBx = bx; _, hBy = by
    o = torch.from_numpy(eA.obs())[None, None]
    a_donor = int(A(o, hA)[0][0, 0].argmax())
    a_native = int(B(o, hBy)[0][0, 0].argmax())
    n_ep += 1
    for arm in arms:
        if arm == "self_swap": h = hBx
        elif arm == "none": h = hBy
        else: h = torch.from_numpy(maps[arm](hA.numpy()).astype(np.float32))
        a = int(B(o, h)[0][0, 0].argmax())
        if a_native != a_donor:
            res[arm]["flip"].append(a == a_donor)
        e = GridWorld(sx)  # replay donor trajectory prefix to reproduce state X
        e.__dict__.update({k: (set(v) if isinstance(v, set) else v) for k, v in eA.__dict__.items() if k != "rng"})
        e.res = set(eA.res)
        res[arm]["cont"].append(continue_B(e, h))
out = {"episodes": n_ep, "calib_pairs": int(len(HA)), "arms": {}}
for arm in arms:
    f = np.array(res[arm]["flip"], float); c = np.array(res[arm]["cont"])
    out["arms"][arm] = {"transfer_acc": float(f.mean()), "ci95": wilson(f.mean(), len(f)), "n_discordant": len(f),
                        "continuation_collected": float(c.mean()), "cont_se": float(c.std() / np.sqrt(len(c)))}
    print(f"{arm:20s} transfer {f.mean():.3f} (n={len(f)})  continuation {c.mean():.3f}")
json.dump(out, open("reports/p01_platos_key_analogue.json", "w"), indent=1)
