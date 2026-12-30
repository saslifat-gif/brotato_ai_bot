"""Bull policy ranks the current buttons only. It never reads teacher scores."""

import torch, numpy as np, hashlib
from torch import nn
from torch.nn import functional as F
from collect import STATS, ROLES, POOL, HERE, ns, frame, track

POOL_SHA = hashlib.sha256((HERE / "pool.json").read_bytes()).hexdigest()
cards = {
    c["id"]: c
    for k in ("shop", "upgrade", "item_found")
    for _, page in POOL[k]
    for c in page
}
ids = {name: i + 1 for i, name in enumerate(sorted(cards))}
scale = [
    120,
    30,
    60,
    40,
    50,
    15,
    10,
    10,
    60,
    40,
    50,
    90,
    60,
    20,
    40,
    3,
    30,
    20,
    40,
    30,
    100,
    20,
]
delta = [6, 2, 4, 5, 5, 3, 3, 3, 8, 15, 15, 8, 10, 6, 15, 1, 10, 3, 8, 5, 30, 6]


def features(c):
    d = ns.stats_of([c])
    return [(1 + c["tier"]) / 4, c["base_value"] / 100] + [
        d[s] / v for s, v in zip(STATS, delta)
    ]


cache = {k: features(c) for k, c in cards.items()}
zero = [0.0] * 24
rolevec = {k: [int(k == r) for r in ROLES] for k in ROLES}


def arrays(n):
    return (
        np.zeros((n, 32), "f"),
        np.zeros((n, 10, 42), "f"),
        np.zeros((n, 10), "int64"),
        np.zeros((n, 10), "?"),
    )


def encode(row, out, i):
    w, phase, cash, paid, free, held, gen, stats, acts = row
    state, options, names, allowed = out
    state[i] = [
        w / 20,
        cash / 400,
        min(cash, 100) / 100,
        paid / 6,
        free / 3,
        held / 2,
        gen / 2,
        phase == "shop",
        phase == "upgrade",
        phase == "item_found",
    ] + [v / s for v, s in zip(stats, scale)]
    for j, (role, name, on, cost, locked, num, age, flipped) in enumerate(acts):
        names[i, j] = ids.get(name, 0)
        options[i, j] = (
            rolevec[role]
            + [
                on,
                cost / 120,
                locked,
                num / 3,
                age / 4,
                flipped,
                cost <= cash,
                min(3, cost / max(1, cash)),
                min(2, max(-2, (cash - cost) / 60)),
                min(3, cash / max(1, cost)),
                bool(name),
            ]
            + cache.get(name, zero)
        )
        allowed[i, j] = on


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(112), nn.Linear(112, 336))
        self.out = nn.Linear(112, 112)
        self.ff = nn.Sequential(
            nn.LayerNorm(112), nn.Linear(112, 276), nn.GELU(), nn.Linear(276, 112)
        )

    def forward(self, x, present):
        b, t, d = x.shape
        q, k, v = self.q(x).view(b, t, 3, 4, 28).permute(2, 0, 3, 1, 4).unbind(0)
        att = F.scaled_dot_product_attention(
            q, k, v, attn_mask=present[:, None, None, :]
        )
        x = x + self.out(att.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Trader(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Linear(32, 112)
        self.opts = nn.Linear(42, 112)
        self.emb = nn.Embedding(len(ids) + 1, 112)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Sequential(nn.LayerNorm(112), nn.Linear(112, 1))

    def forward(self, s, a, n, m):
        tokens = self.opts(a) + self.emb(n) * 0.15
        x = torch.cat([self.state(s)[:, None, :], tokens], 1)
        visible = torch.cat([torch.ones_like(m[:, :1]), a[:, :, :7].sum(-1) > 0], 1)
        for b in self.blocks:
            x = b(x, visible)
        return self.head(x[:, 1:]).squeeze(-1).float().masked_fill(~m, -1.0e6)


def load(path):
    d = torch.load(path, weights_only=True, map_location="cpu")
    assert d["pool"] == POOL_SHA and d["ids"] == ids
    net = Trader()
    net.load_state_dict(d["model"])
    return net.eval()
