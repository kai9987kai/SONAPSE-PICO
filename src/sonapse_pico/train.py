"""Training: supervised BC, output KD, aligned hidden KD (Procrustes), controls, QAT hooks."""
import numpy as np, torch, torch.nn.functional as F
from .align import ProcrustesMap


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s)


def hidden_for_kd(model, hs):
    return hs


@torch.no_grad()
def collect_hidden(model, X, bs=256):
    out = []
    for i in range(0, len(X), bs):
        _, hs = model(torch.from_numpy(X[i:i + bs]))
        out.append(hs.numpy())
    return np.concatenate(out)


def train(model, X, Y, epochs=30, bs=64, lr=3e-3, seed=0, teacher=None, kd_T=2.0, w_kd=0.0,
          hidden_mode=None, w_hid=0.0, refit_every=10, Xv=None, Yv=None, log=None, quant_bits=None):
    """hidden_mode: None | 'procrustes' | 'shuffled' | 'learned' | 'ridge-free' ...
    Teacher signals are computed on the fly from a frozen teacher (training-only)."""
    set_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    n = len(X)
    proj = None
    amap = None
    mask_np = Y >= 0
    if hidden_mode == "learned":
        Ht = teacher_hidden_dim(teacher)
        Hs = model_hidden_dim(model)
        proj = torch.nn.Linear(Ht, Hs)
        opt.add_param_group({"params": proj.parameters()})
    TH = collect_hidden(teacher, X) if (teacher is not None and hidden_mode) else None
    TL = None
    if teacher is not None and w_kd > 0:
        with torch.no_grad():
            TL = torch.cat([teacher(Xt[i:i + 256])[0] for i in range(0, n, 256)])
    hist = []
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        if hidden_mode in ("procrustes", "shuffled") and (ep % refit_every == 0):
            SH = collect_hidden(model, X)
            A, B = TH[mask_np], SH[mask_np]
            if hidden_mode == "shuffled":
                A = A[np.random.default_rng(seed + ep).permutation(len(A))]
            amap = ProcrustesMap("norm").fit(A, B)
            mapped = torch.from_numpy(amap(TH.reshape(-1, TH.shape[-1])).reshape(*TH.shape[:2], -1).astype(np.float32))
        perm = torch.randperm(n, generator=g)
        model.train()
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x, y = Xt[idx], Yt[idx]
            m = (y >= 0)
            logits, hs = model(x)
            loss = F.cross_entropy(logits[m], y[m])
            if TL is not None:
                tl = TL[idx][m] / kd_T
                loss = loss + w_kd * kd_T ** 2 * F.kl_div(F.log_softmax(logits[m] / kd_T, -1),
                                                          F.log_softmax(tl, -1), log_target=True, reduction="batchmean")
            if hidden_mode in ("procrustes", "shuffled"):
                tgt = mapped[idx][m]
                loss = loss + w_hid * F.mse_loss(hs[m], tgt)
            elif hidden_mode == "learned":
                th = torch.from_numpy(TH[idx.numpy()])[m]
                loss = loss + w_hid * F.mse_loss(proj(th), hs[m])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        rec = {"epoch": ep, "loss": tot / n}
        if Xv is not None:
            rec["val_acc"] = action_acc(model, Xv, Yv)
        hist.append(rec)
        if log:
            log(rec)
    return hist


def teacher_hidden_dim(t):
    return t.hidden if t.kind == "gru" else t.R * t.Hr


model_hidden_dim = teacher_hidden_dim


@torch.no_grad()
def action_acc(model, X, Y, bs=256):
    model.eval()
    c = t = 0
    for i in range(0, len(X), bs):
        lg, _ = model(torch.from_numpy(X[i:i + bs]))
        y = torch.from_numpy(Y[i:i + bs]); m = y >= 0
        c += (lg.argmax(-1)[m] == y[m]).sum().item(); t += m.sum().item()
    return c / max(t, 1)
