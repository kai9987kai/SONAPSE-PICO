"""Clean-process evaluation of an exported .pico: imports ONLY runtime.py, env.py, experts.py (task infra)
+ NumPy. Sockets are disabled; torch import is blocked to prove independence. Prints JSON metrics."""
import sys, json, time, socket, builtins, os
_real_import = builtins.__import__
def _guard(name, *a, **k):
    if name.split(".")[0] in ("torch", "sonapse_pico.train", "requests", "urllib3"):
        raise ImportError(f"blocked import {name} in standalone mode")
    return _real_import(name, *a, **k)
builtins.__import__ = _guard
def _nonet(*a, **k): raise RuntimeError("network disabled in standalone eval")
socket.socket.connect = _nonet; socket.create_connection = _nonet
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from runtime import PicoAgent
from env import GridWorld, TEST0, obs_dim

try:
    import psutil; proc = psutil.Process()
    rss = lambda: proc.memory_info().rss
except ImportError:
    rss = lambda: -1


def run(ag, seeds, kw):
    envs = [GridWorld(s, **kw) for s in seeds]
    ag.reset(len(envs)); n = 0; t0 = time.perf_counter()
    for _ in range(envs[0].max_steps):
        if all(e.done for e in envs): break
        a = ag.step(np.stack([e.obs() for e in envs])); n += 1
        for e, ai in zip(envs, a):
            if not e.done: e.step(int(ai))
    s = np.array([e.success for e in envs], float)
    return {"success": float(s.mean()), "n": len(s), "collected": float(np.mean([e.collected / e.n_res for e in envs])),
            "steps": float(np.mean([e.t for e in envs]))}


if __name__ == "__main__":
    path, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    r0 = rss(); t0 = time.perf_counter(); ag = PicoAgent(path); load_s = time.perf_counter() - t0
    r_load = rss()
    # single-step latency, batch 1
    ag.reset(1); x = np.zeros((1, obs_dim()), np.float32)
    for _ in range(50): ag.step(x)
    t0 = time.perf_counter()
    for _ in range(2000): ag.step(x)
    lat = (time.perf_counter() - t0) / 2000
    res = {"load_sec": load_s, "rss_before_load": r0, "rss_after_load": r_load, "step_latency_us_b1": lat * 1e6,
           "test": run(ag, range(TEST0, TEST0 + n), {}),
           "test_noise05": run(ag, range(TEST0 + 100_000, TEST0 + 100_000 + n // 2), {"noise": 0.05}),
           "test_big15_res6_t90": run(ag, range(TEST0 + 200_000, TEST0 + 200_000 + n // 2), {"size": 15, "n_res": 6, "max_steps": 90}),
           "test_dense_walls": run(ag, range(TEST0 + 300_000, TEST0 + 300_000 + n // 2), {"wall_p": 0.28})}
    res["peak_rss"] = rss()
    print(json.dumps(res))
