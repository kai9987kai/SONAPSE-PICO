import sys, os, numpy as np, torch, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sonapse_pico.align import ProcrustesMap, RidgeMap, RandomOrthoMap
from sonapse_pico.fmt import export, quant_rows, pack_i4, fake_quant
from sonapse_pico.runtime import PicoAgent, parse, unpack_i4, PicoFormatError
from sonapse_pico.models import GRUPolicy, ConnectomePolicy
from sonapse_pico.env import GridWorld, obs_dim, TRAIN0, VAL0, TEST0
from sonapse_pico.experts import MapperExpert


def test_procrustes_recovers_orthogonal():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((500, 16)); Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    B = 3.0 * A @ Q.T + 5
    m = ProcrustesMap("norm").fit(A, B)
    assert np.allclose(m(A), B, atol=1e-8) and abs(m.s - 3) < 1e-8
    assert abs(ProcrustesMap("lsq").fit(A, B).s - 3) < 1e-8


def test_procrustes_rectangular_semi_orthogonal():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((300, 32)); B = A[:, :8] * 2
    m = ProcrustesMap().fit(A, B)
    assert m.R.shape == (8, 32) and np.allclose(m.R @ m.R.T, np.eye(8), atol=1e-8)
    assert m.rank_limit == 8


def test_degenerate_inputs_rejected():
    with pytest.raises(ValueError):
        ProcrustesMap().fit(np.ones((10, 4)), np.random.randn(10, 4))
    with pytest.raises(ValueError):
        ProcrustesMap().fit(np.full((10, 4), np.nan), np.random.randn(10, 4))


def test_shuffled_and_random_controls_worse():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((400, 12)); Q, _ = np.linalg.qr(rng.standard_normal((12, 12))); B = A @ Q.T
    good = np.mean((ProcrustesMap().fit(A, B)(A) - B) ** 2)
    shuf = np.mean((ProcrustesMap().fit(A, B[rng.permutation(400)])(A) - B) ** 2)
    rnd = np.mean((RandomOrthoMap().fit(A, B)(A) - B) ** 2)
    assert good < 1e-10 and shuf > 0.5 and rnd > 0.5


def test_int4_roundtrip():
    q = np.random.default_rng(3).integers(-7, 8, size=(5, 7)).astype(np.int8)
    assert np.array_equal(unpack_i4(pack_i4(q), q.size).reshape(5, 7), q)


def test_quant_per_row_scale_broadcast_and_range():
    w = np.random.default_rng(4).standard_normal((6, 9)).astype(np.float32); w[2] *= 100
    for b, qm in [(8, 127), (4, 7)]:
        q, s = quant_rows(w, b)
        assert np.abs(q).max() <= qm
        err = np.abs(q * s.astype(np.float32)[:, None] - w).max(1)
        assert (err <= s.astype(np.float32) * 0.51 + 1e-3 * np.abs(w).max(1)).all()


def test_fake_quant_ste_gradient():
    w = torch.randn(4, 5, requires_grad=True)
    fake_quant(w, 4).sum().backward()
    assert torch.allclose(w.grad, torch.ones_like(w))


@pytest.mark.parametrize("kind", ["gru", "connectome"])
@pytest.mark.parametrize("bits", [32, 8, 4])
def test_export_reload_equivalence(tmp_path, kind, bits):
    torch.manual_seed(0)
    D = obs_dim()
    m = GRUPolicy(D, 32) if kind == "gru" else ConnectomePolicy(D, 3, 16)
    p = tmp_path / "m.pico"
    export(m, str(p), bits=bits)
    ag = PicoAgent(str(p)); ag.reset(4)
    x = np.random.default_rng(0).random((4, 10, D)).astype(np.float32)
    with torch.no_grad():
        ref, _ = m(torch.from_numpy(x))
    for t in range(10):
        ag.step(x[:, t])
        tol = 1e-4 if bits == 32 else (0.05 if bits == 8 else 0.5)
        assert np.abs(ag.logits - ref[:, t].numpy()).max() < tol


def test_corrupt_rejected(tmp_path):
    m = GRUPolicy(obs_dim(), 8); p = tmp_path / "m.pico"; export(m, str(p))
    data = bytearray(p.read_bytes())
    for mutate in [lambda d: d.__setitem__(0, 0), lambda d: d.__setitem__(len(d) // 2, d[len(d) // 2] ^ 1),
                   lambda d: d.__delitem__(slice(-10, None))]:
        d = bytearray(data); mutate(d)
        with pytest.raises(PicoFormatError):
            parse(bytes(d))
    with pytest.raises(PicoFormatError):
        parse(b"PICO\x02\x00\x00\x00" + b"\0" * 60)


def test_recurrent_reset_and_stability():
    m = ConnectomePolicy(obs_dim(), 2, 8)
    x = torch.rand(2, 500, obs_dim())
    with torch.no_grad():
        _, hs = m(x)
    assert torch.isfinite(hs).all() and hs.abs().max() <= 1.0 + 1e-6


def test_split_disjoint_and_env_deterministic():
    a, b = GridWorld(VAL0 + 5), GridWorld(VAL0 + 5)
    assert (a.walls == b.walls).all() and a.res == b.res
    assert TRAIN0 + 1_000_000 <= VAL0 and VAL0 + 1_000_000 <= TEST0


def test_expert_solves_episode():
    e = GridWorld(VAL0); m = MapperExpert()
    while not e.done:
        m.observe(e.obs()); a = m.act(); m.commit(a); e.step(a)
    assert e.collected >= 1


def test_compacted_equals_masked():
    from sonapse_pico.compress import prune
    torch.manual_seed(0)
    m = GRUPolicy(obs_dim(), 24)
    small, masked = prune(m, 0.5, "magnitude")
    x = torch.rand(3, 12, obs_dim())
    with torch.no_grad():
        assert torch.allclose(small(x)[0], masked(x)[0], atol=1e-5)
    assert small.hidden == 12
