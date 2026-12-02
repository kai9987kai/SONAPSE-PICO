"""Structured GRU hidden-unit pruning (random / magnitude / causal), physical compaction, QAT wrapper."""
import numpy as np, torch, torch.nn.functional as F
import torch.nn.utils.parametrize as P
from .models import GRUPolicy
from .fmt import fake_quant


def mask_units(m, units):
    """Masked network: zero outgoing weights of `units` -> they no longer influence anything."""
    m2 = GRUPolicy(m.in_dim, m.hidden); m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        m2.rnn.weight_hh_l0[:, units] = 0
        m2.head.weight[:, units] = 0
    return m2


def compact(m, keep):
    """Physically remove all units not in keep (rows of 3 gates, hh columns, head columns)."""
    keep = np.sort(np.asarray(keep)); H = m.hidden
    rows = np.concatenate([keep, keep + H, keep + 2 * H])
    sd = m.state_dict()
    n = GRUPolicy(m.in_dim, len(keep))
    n.load_state_dict({
        "rnn.weight_ih_l0": sd["rnn.weight_ih_l0"][rows], "rnn.weight_hh_l0": sd["rnn.weight_hh_l0"][rows][:, keep],
        "rnn.bias_ih_l0": sd["rnn.bias_ih_l0"][rows], "rnn.bias_hh_l0": sd["rnn.bias_hh_l0"][rows],
        "head.weight": sd["head.weight"][:, keep], "head.bias": sd["head.bias"]})
    return n


@torch.no_grad()
def _nll(m, X, Y):
    lg, _ = m(torch.from_numpy(X)); y = torch.from_numpy(Y); k = y >= 0
    return F.cross_entropy(lg[k], y[k]).item()


@torch.no_grad()
def importance(m, method, Xc=None, Yc=None, seed=0):
    H = m.hidden
    if method == "random":
        return np.random.default_rng(seed).random(H)
    if method == "magnitude":
        return (m.rnn.weight_hh_l0.norm(dim=0) + m.head.weight.norm(dim=0)).numpy()
    if method == "causal":  # loss increase when the unit is causally disconnected (calibration = TRAIN data)
        base = _nll(m, Xc, Yc)
        return np.array([_nll(mask_units(m, [j]), Xc, Yc) - base for j in range(H)])
    raise ValueError(method)


def prune(m, frac, method, Xc=None, Yc=None, seed=0):
    imp = importance(m, method, Xc, Yc, seed)
    k = int(round(m.hidden * (1 - frac)))
    keep = np.argsort(-imp)[:k]
    drop = np.setdiff1d(np.arange(m.hidden), keep)
    return compact(m, keep), mask_units(m, drop)


class _FQ(torch.nn.Module):
    def __init__(s, bits): super().__init__(); s.bits = bits
    def forward(s, w): return fake_quant(w, s.bits)


def add_qat(m, bits):
    for mod, name in [(m.rnn, "weight_ih_l0"), (m.rnn, "weight_hh_l0"), (m.head, "weight")]:
        P.register_parametrization(mod, name, _FQ(bits))
    return m


def strip_qat(m):
    for mod, name in [(m.rnn, "weight_ih_l0"), (m.rnn, "weight_hh_l0"), (m.head, "weight")]:
        P.remove_parametrizations(mod, name, leave_parametrized=False)
    return m
