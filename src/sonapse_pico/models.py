"""Students. GRUPolicy = conventional recurrent baseline. ConnectomePolicy = region-structured
block-sparse gated recurrent graph:  z = W_in x + W_rec h + b ; g = sigmoid(Wg_in x + Wg_rec h + bg)
h' = (1-g)*h + g*tanh(z) ; y = head(h_out_region). W_rec/Wg_rec only have the blocks in `edges`
(trained with an explicit mask, exported as the physical blocks only)."""
import torch, torch.nn as nn


class GRUPolicy(nn.Module):
    kind = "gru"

    def __init__(self, in_dim, hidden, n_act=4):
        super().__init__()
        self.in_dim, self.hidden = in_dim, hidden
        self.rnn = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_act)

    def forward(self, x, h0=None):
        hs, h = self.rnn(x, h0 if h0 is None else h0.unsqueeze(0))
        return self.head(hs), hs

    def config(self):
        return {"kind": "gru", "in_dim": self.in_dim, "hidden": self.hidden}


def default_edges(R):
    # sensory(0) -> ... -> output(R-1), self loops, feed-forward chain, feedback, input region 0 -> last skip
    e = {(i, i) for i in range(R)} | {(i + 1, i) for i in range(R - 1)} | {(i, i + 1) for i in range(R - 1)}
    e.add((R - 1, 0))  # (dst, src): skip from sensory to output region
    return sorted(e)


class ConnectomePolicy(nn.Module):
    kind = "connectome"

    def __init__(self, in_dim, regions=4, region_size=64, edges=None, input_regions=None, n_act=4):
        super().__init__()
        R, H = regions, region_size
        self.in_dim, self.R, self.Hr = in_dim, R, H
        self.edges = [tuple(e) for e in (edges or default_edges(R))]
        self.input_regions = list(input_regions if input_regions is not None else range(R))
        N = R * H
        self.W_in = nn.Linear(in_dim, 2 * N)             # candidate + gate
        self.blocks = nn.ParameterList([nn.Parameter(torch.randn(2, H, H) * (0.9 / (H ** 0.5))) for _ in self.edges])
        m = torch.zeros(N)
        for r in self.input_regions:
            m[r * H:(r + 1) * H] = 1
        self.register_buffer("in_mask", torch.cat([m, m]).unsqueeze(1))
        nn.init.constant_(self.W_in.bias[N:], -1.0)
        self.head = nn.Linear(H, n_act)

    def rec(self, h):
        B = h.shape[0]
        hr = h.view(B, self.R, self.Hr)
        outs = [[0, 0] for _ in range(self.R)]
        for (dst, src), W in zip(self.edges, self.blocks):
            v = hr[:, src]
            outs[dst][0] = outs[dst][0] + v @ W[0].T
            outs[dst][1] = outs[dst][1] + v @ W[1].T
        zc = torch.cat([o[0] if torch.is_tensor(o[0]) else h.new_zeros(B, self.Hr) for o in outs], 1)
        zg = torch.cat([o[1] if torch.is_tensor(o[1]) else h.new_zeros(B, self.Hr) for o in outs], 1)
        return zc, zg

    def forward(self, x, h0=None):
        B, T, _ = x.shape
        N = self.R * self.Hr
        h = x.new_zeros(B, N) if h0 is None else h0
        Win = self.W_in.weight * self.in_mask
        xi = x @ Win.T + self.W_in.bias
        hs = []
        for t in range(T):
            zc, zg = self.rec(h)
            g = torch.sigmoid(xi[:, t, N:] + zg)
            h = (1 - g) * h + g * torch.tanh(xi[:, t, :N] + zc)
            hs.append(h)
        hs = torch.stack(hs, 1)
        return self.head(hs[..., -self.Hr:]), hs

    def config(self):
        return {"kind": "connectome", "in_dim": self.in_dim, "regions": self.R, "region_size": self.Hr,
                "edges": [list(e) for e in self.edges], "input_regions": self.input_regions}


def build(cfg):
    cfg = dict(cfg)
    k = cfg.pop("kind")
    return GRUPolicy(**cfg) if k == "gru" else ConnectomePolicy(**cfg)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
