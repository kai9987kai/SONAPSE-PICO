"""Exporter: torch student -> .pico (+ manifest.json). Quantization helpers (PTQ + fake-quant for QAT)."""
import hashlib, json, os, struct
import numpy as np, torch
from .runtime import MAGIC, VERSION


def quant_rows(w, bits):
    qmax = 127 if bits == 8 else 7
    s = np.abs(w).max(1) / qmax
    s = np.where(s == 0, 1.0, s).astype(np.float16)
    q = np.clip(np.round(w / s.astype(np.float32)[:, None]), -qmax, qmax).astype(np.int8)
    return q, s


def pack_i4(q):
    v = (q.ravel().astype(np.int16) & 0x0F).astype(np.uint8)
    if v.size % 2:
        v = np.append(v, np.uint8(0))
    return (v[0::2] | (v[1::2] << 4)).tobytes()


def fake_quant(w, bits):
    """Per-row symmetric fake quantization with straight-through estimator (QAT)."""
    qmax = 127 if bits == 8 else 7
    s = (w.detach().abs().amax(1, keepdim=True) / qmax).clamp_min(1e-8)
    s = s.half().float()
    q = torch.clamp(torch.round(w / s), -qmax, qmax) * s
    return w + (q - w).detach()


def student_tensors(model):
    """Map trained module -> runtime tensor dict (physically compact: only existing blocks)."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    if model.kind == "gru":
        T = {"w_ih": sd["rnn.weight_ih_l0"], "w_hh": sd["rnn.weight_hh_l0"],
             "b_ih": sd["rnn.bias_ih_l0"][None], "b_hh": sd["rnn.bias_hh_l0"][None]}
    else:
        w_in = sd["W_in.weight"] * sd["in_mask"]
        T = {"w_in": w_in, "b_in": sd["W_in.bias"][None]}
        H = model.Hr
        for k in range(len(model.edges)):
            T[f"blk{k}"] = sd[f"blocks.{k}"].reshape(2 * H, H)
    T["head_w"], T["head_b"] = sd["head.weight"], sd["head.bias"][None]
    return T


def export(model, path, bits=8, meta=None, keep_fp32=("b_ih", "b_hh", "b_in", "head_b"), head_bits=None):
    T = student_tensors(model)
    payload = bytearray()
    entries = []

    def add(b):
        o = len(payload); payload.extend(b)
        while len(payload) % 4:
            payload.append(0)
        return o

    for name, w in T.items():
        w = np.ascontiguousarray(w, np.float32)
        b = head_bits if (name == "head_w" and head_bits) else bits
        if name in keep_fp32 or b == 32:
            e = {"name": name, "dtype": "f32", "shape": list(w.shape)}
            raw = w.astype("<f4").tobytes()
        elif b == 16:
            e = {"name": name, "dtype": "f16", "shape": list(w.shape)}
            raw = w.astype("<f2").tobytes()
        else:
            q, s = quant_rows(w, b)
            raw = q.tobytes() if b == 8 else pack_i4(q)
            e = {"name": name, "dtype": "i8" if b == 8 else "i4", "shape": list(w.shape)}
            e["scale"] = {"offset": add(s.astype("<f2").tobytes()), "nbytes": 2 * w.shape[0]}
        e["offset"] = add(raw); e["nbytes"] = len(raw)
        entries.append(e)
    hdr = json.dumps({"model": model.config(), "tensors": entries, "meta": meta or {}},
                     separators=(",", ":"), sort_keys=True).encode()
    head = struct.pack("<4sHHI", MAGIC, VERSION, 0, len(hdr)) + hdr
    head += b"\0" * ((-len(head)) % 8)
    body = head + bytes(payload)
    body += hashlib.sha256(body).digest()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(body)
    return {"bytes": len(body), "header_bytes": len(head), "payload_bytes": len(payload),
            "sha256": hashlib.sha256(body).hexdigest(), "tensors": entries}


def byte_breakdown(path):
    from .runtime import load
    hdr, _ = load(path)
    rows = [(t["name"], t["dtype"], t["nbytes"], t.get("scale", {}).get("nbytes", 0)) for t in hdr["tensors"]]
    return rows


def from_pico(path):
    """Rebuild a trainable torch model from an exported .pico (dequantized weights) — for live continued learning."""
    from .runtime import load
    from .models import build
    hdr, T = load(path)
    m = build(hdr["model"])
    sd = m.state_dict()
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))
    if m.kind == "gru":
        sd.update({"rnn.weight_ih_l0": t(T["w_ih"]), "rnn.weight_hh_l0": t(T["w_hh"]),
                   "rnn.bias_ih_l0": t(T["b_ih"][0]), "rnn.bias_hh_l0": t(T["b_hh"][0])})
    else:
        sd.update({"W_in.weight": t(T["w_in"]), "W_in.bias": t(T["b_in"][0])})
        for k in range(len(m.edges)):
            sd[f"blocks.{k}"] = t(T[f"blk{k}"].reshape(2, m.Hr, m.Hr))
    sd.update({"head.weight": t(T["head_w"]), "head.bias": t(T["head_b"][0])})
    m.load_state_dict(sd)
    bits = {"i8": 8, "i4": 4, "f16": 16, "f32": 32}[next(x["dtype"] for x in hdr["tensors"] if x["name"] == "head_w")]
    return m, bits
