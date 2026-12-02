"""Partially observable grid resource-collection world (NEW infrastructure, not reused evidence).

Seeds define layouts; splits are by seed range (group split before any data generation):
train [0, 1e6), validation [1e6, 2e6), test [2e6, 3e6).
"""
import numpy as np
from collections import deque

ACTIONS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
N_ACT = 4
TRAIN0, VAL0, TEST0 = 0, 1_000_000, 2_000_000


def obs_dim(view=2):
    w = 2 * view + 1
    return 2 * w * w + N_ACT + 1


class GridWorld:
    def __init__(self, seed, size=13, n_res=5, wall_p=0.18, max_steps=60, view=2, noise=0.0):
        self.size, self.n_res, self.wall_p = size, n_res, wall_p
        self.max_steps, self.view, self.noise = max_steps, view, noise
        self.rng = np.random.default_rng(seed)
        self._gen()

    def _gen(self):
        s = self.size
        while True:
            w = (self.rng.random((s, s)) < self.wall_p)
            w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
            free = np.argwhere(~w)
            if len(free) < self.n_res + 5:
                continue
            idx = self.rng.choice(len(free), self.n_res + 1, replace=False)
            pos = tuple(free[idx[0]])
            res = {tuple(free[i]) for i in idx[1:]}
            reach = bfs_dist(w, pos)
            if all(reach[r] >= 0 for r in res):
                break
        self.walls, self.pos, self.res = w, pos, res
        self.t, self.last_a, self.got = 0, -1, 0.0
        self.collected = 0

    def obs(self):
        v, s = self.view, self.size
        W = 2 * v + 1
        o = np.zeros((2, W, W), np.float32)
        for i in range(W):
            for j in range(W):
                y, x = self.pos[0] + i - v, self.pos[1] + j - v
                if 0 <= y < s and 0 <= x < s:
                    o[0, i, j] = self.walls[y, x]
                    o[1, i, j] = (y, x) in self.res
                else:
                    o[0, i, j] = 1
        if self.noise > 0:
            flip = self.rng.random(o.shape) < self.noise
            o = np.where(flip, 1 - o, o).astype(np.float32)
        la = np.zeros(N_ACT + 1, np.float32)
        if self.last_a >= 0:
            la[self.last_a] = 1
        la[-1] = self.got
        return np.concatenate([o.ravel(), la])

    def step(self, a):
        dy, dx = ACTIONS[a]
        ny, nx = self.pos[0] + dy, self.pos[1] + dx
        if not self.walls[ny, nx]:
            self.pos = (ny, nx)
        self.got = 0.0
        if self.pos in self.res:
            self.res.discard(self.pos)
            self.got = 1.0
            self.collected += 1
        self.t += 1
        self.last_a = a
        return self.done

    @property
    def success(self):
        return len(self.res) == 0

    @property
    def done(self):
        return self.success or self.t >= self.max_steps


def bfs_dist(walls, start):
    d = -np.ones(walls.shape, int)
    d[start] = 0
    q = deque([start])
    while q:
        y, x = q.popleft()
        for dy, dx in ACTIONS:
            n = (y + dy, x + dx)
            if 0 <= n[0] < walls.shape[0] and 0 <= n[1] < walls.shape[1] and not walls[n] and d[n] < 0:
                d[n] = d[y, x] + 1
                q.append(n)
    return d
