"""Plato's Key style alignment: centred orthogonal (semi-orthogonal for rectangular) Procrustes
with one global scale. Source-verified (Hazy Research blog, 2026-11-25):
    mapped(z_A) = mu_B + s * R (z_A - mu_A),   R = U V^T from thin SVD of  Zb~ Za~^T = U S V^T
Scale variants kept DISTINCT:
    'norm'  : s = ||Zb~||_F / ||Za~||_F  (match recipient spread; the blog's choice)
    'lsq'   : s = trace(S) / ||Za~||_F^2 (least-squares scaled Procrustes; blog reports it underestimates)
    'none'  : s = 1
Matrices here are row-major samples: A [n, dA], B [n, dB]."""
import numpy as np


class ProcrustesMap:
    def __init__(self, scale="norm"):
        self.scale = scale

    def fit(self, A, B):
        A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
        if not (np.isfinite(A).all() and np.isfinite(B).all()):
            raise ValueError("non-finite calibration activations")
        if A.shape[0] != B.shape[0] or A.shape[0] < 2:
            raise ValueError("need >=2 matched pairs")
        self.mu_a, self.mu_b = A.mean(0), B.mean(0)
        Ac, Bc = A - self.mu_a, B - self.mu_b
        M = Bc.T @ Ac                                     # [dB, dA] = Zb~ Za~^T
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        self.R = U @ Vt                                   # [dB, dA], semi-orthogonal
        na2 = (Ac ** 2).sum()
        if na2 < 1e-12:
            raise ValueError("zero-variance source activations")
        if self.scale == "norm":
            self.s = float(np.sqrt((Bc ** 2).sum() / na2))
        elif self.scale == "lsq":
            self.s = float(S.sum() / na2)
        else:
            self.s = 1.0
        self.rank = int((S > S.max() * 1e-8).sum()) if S.size else 0
        self.rank_limit = min(A.shape[1], B.shape[1])
        return self

    def __call__(self, A):
        return self.mu_b + self.s * (np.asarray(A) - self.mu_a) @ self.R.T


class RidgeMap:
    def __init__(self, lam=1e-2):
        self.lam = lam

    def fit(self, A, B):
        self.mu_a, self.mu_b = A.mean(0), B.mean(0)
        Ac, Bc = A - self.mu_a, B - self.mu_b
        lam = self.lam * np.trace(Ac.T @ Ac) / Ac.shape[1]
        self.W = np.linalg.solve(Ac.T @ Ac + lam * np.eye(A.shape[1]), Ac.T @ Bc)
        return self

    def __call__(self, A):
        return self.mu_b + (np.asarray(A) - self.mu_a) @ self.W


class RandomOrthoMap(ProcrustesMap):
    def fit(self, A, B, seed=0):
        super().fit(A, B)
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((max(self.R.shape), min(self.R.shape))))
        self.R = Q if self.R.shape[0] >= self.R.shape[1] else Q.T
        return self


def shuffled_fit(mapper, A, B, seed=0):
    p = np.random.default_rng(seed).permutation(len(A))
    return mapper.fit(A, B[p])
