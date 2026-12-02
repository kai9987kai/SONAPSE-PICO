"""Expert trajectory generation, bounded DAgger relabelling, batched policy rollouts."""
import numpy as np, torch
from .env import GridWorld, obs_dim
from .experts import MapperExpert


def expert_dataset(seeds, env_kw=None, student=None, beta=1.0, rng_seed=0):
    """Roll out mixture policy (expert w.p. beta, else student argmax); label every step with the
    non-privileged expert's action on the visited history (DAgger)."""
    env_kw = env_kw or {}
    rng = np.random.default_rng(rng_seed)
    envs = [GridWorld(s, **env_kw) for s in seeds]
    T = envs[0].max_steps
    D = obs_dim(envs[0].view)
    X = np.zeros((len(envs), T, D), np.float32)
    Y = np.full((len(envs), T), -100, np.int64)
    experts = [MapperExpert(view=envs[0].view, seed=s) for s in seeds]
    h = None
    for t in range(T):
        alive = [i for i, e in enumerate(envs) if not e.done]
        if not alive:
            break
        for i in alive:
            X[i, t] = envs[i].obs()
            experts[i].observe(X[i, t])
            Y[i, t] = experts[i].act()
        if student is not None:
            with torch.no_grad():
                logits, hs = student(torch.from_numpy(X[:, t:t + 1]), h)
                h = hs[:, -1] if student.kind == "connectome" else hs[:, -1]
                sa = logits[:, 0].argmax(-1).numpy()
        for i in alive:
            a = int(Y[i, t]) if (student is None or rng.random() < beta) else int(sa[i])
            experts[i].commit(a)
            envs[i].step(a)
    return X, Y


class NumpyPolicyAdapter:
    pass


def rollout(policy_step, seeds, env_kw=None, reset=None, record=False):
    """policy_step(obs[B,D]) -> actions[B]; steps all envs in lockstep. Returns metrics dict."""
    env_kw = env_kw or {}
    envs = [GridWorld(s, **env_kw) for s in seeds]
    if reset:
        reset(len(envs))
    for t in range(envs[0].max_steps):
        if all(e.done for e in envs):
            break
        obs = np.stack([e.obs() for e in envs])
        acts = policy_step(obs)
        for e, a in zip(envs, acts):
            if not e.done:
                e.step(int(a))
    succ = np.array([e.success for e in envs], float)
    steps = np.array([e.t for e in envs], float)
    frac = np.array([e.collected / e.n_res for e in envs], float)
    return {"success": succ, "steps": steps, "collected_frac": frac}


def torch_stepper(model):
    st = {"h": None}

    def reset(n):
        st["h"] = None

    @torch.no_grad()
    def step(obs):
        x = torch.from_numpy(obs).unsqueeze(1)
        logits, hs = model(x, st["h"])
        st["h"] = hs[:, -1]
        return logits[:, 0].argmax(-1).numpy()
    return step, reset


def wilson(p, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - w), min(1.0, c + w))
