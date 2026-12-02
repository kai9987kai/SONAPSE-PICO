"""Algorithmic policies.

MapperExpert: NON-privileged expert (same information as the student: egocentric views +
its own action history). It dead-reckons a map, goes to the nearest known resource, else the
nearest frontier. This is the imitation teacher-of-record and the algorithmic baseline.
OracleBFS: privileged (sees full map) greedy nearest-resource upper reference.
"""
import numpy as np
from collections import deque
from .env import ACTIONS


def _bfs_first_action(passable, start, is_target):
    H, W = passable.shape
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c != start and is_target(c):
            while prev[c] != start:
                c = prev[c]
            d = (c[0] - start[0], c[1] - start[1])
            return int(np.where((ACTIONS == d).all(1))[0][0])
        for dy, dx in ACTIONS:
            n = (c[0] + dy, c[1] + dx)
            if 0 <= n[0] < H and 0 <= n[1] < W and n not in prev and passable[n]:
                prev[n] = c
                q.append(n)
    return None


class MapperExpert:
    """Works in a local frame centred on the start, reconstructed from observations only."""

    def __init__(self, view=2, span=41, seed=0):
        self.view, self.span = view, span
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.map = -np.ones((self.span, self.span), np.int8)  # -1 unknown, 0 free, 1 wall
        self.res = np.zeros((self.span, self.span), bool)
        self.pos = (self.span // 2, self.span // 2)
        self.prev_pos = None
        self.pending = None

    def observe(self, obs):
        v = self.view
        W = 2 * v + 1
        o = obs[: 2 * W * W].reshape(2, W, W)
        # dead-reckon: last action moved us iff target cell was not a wall
        if self.pending is not None:
            dy, dx = ACTIONS[self.pending]
            n = (self.pos[0] + dy, self.pos[1] + dx)
            if self.map[n] != 1:
                self.pos = n
            self.pending = None
        y0, x0 = self.pos[0] - v, self.pos[1] - v
        self.map[y0:y0 + W, x0:x0 + W] = o[0].astype(np.int8)
        self.res[y0:y0 + W, x0:x0 + W] = o[1] > 0.5
        self.res[self.pos] = False

    def act(self):
        free = self.map == 0
        a = None
        if self.res.any():
            a = _bfs_first_action(free, self.pos, lambda c: self.res[c])
        if a is None:
            unk = self.map == -1
            def frontier(c):
                y, x = c
                return unk[y - 1:y + 2, x - 1:x + 2].any()
            a = _bfs_first_action(free, self.pos, frontier)
        if a is None:
            a = int(self.rng.integers(4))
        return a

    def commit(self, a):
        self.pending = a


class OracleBFS:
    def act(self, env):
        a = _bfs_first_action(~env.walls, env.pos, lambda c: c in env.res)
        return 0 if a is None else a
