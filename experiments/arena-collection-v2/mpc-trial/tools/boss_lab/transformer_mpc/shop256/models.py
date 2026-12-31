"""Shop policies on the same 40 inputs, with a shared external legality mask."""

from pathlib import Path
import sys, torch, math, time, json
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "jepa"))
from bridge import ev

NAMES = ev.shop.NAMES


class ShopTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Linear(40, 112)
        self.id = nn.Embedding(17, 112)
        self.local = nn.Linear(4, 112)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    112,
                    4,
                    325,
                    0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(112), nn.Linear(112, 1))
        self.register_buffer("special", torch.tensor([[15, 16]]))

    def forward(self, x):
        # The simulator offers up to four categories. Recorded multi-stat items can expose more.
        x = x.reshape(-1, 40)
        width = max(4, int(x[:, 16:31].sum(-1).max().item()))
        offered, indices = x[:, 16:31].topk(width, dim=-1)
        ids = torch.cat((indices, self.special.expand(x.size(0), 2)), dim=1)
        state = self.state(x)
        levels = torch.cat((x[:, :15], x[:, 36:37], x[:, 32:33]), dim=1)
        amount = levels.gather(1, ids)
        weapons = x[:, 12:16].sum(1, keepdim=True).expand_as(amount)
        numeric = torch.stack(
            (
                amount,
                weapons,
                x[:, 33:34].expand_as(amount),
                x[:, 31:32].expand_as(amount),
            ),
            -1,
        )
        options = self.id(ids) + self.local(numeric)
        empty = torch.cat(
            (offered == 0, torch.zeros_like(ids[:, :2], dtype=torch.bool)), dim=1
        )
        options = torch.where(empty[:, :, None], state[:, None], options)
        tokens = torch.cat((state[:, None], options), 1)
        for block in self.blocks:
            tokens = block(tokens)
        values = self.head(tokens[:, 1:]).squeeze(-1)
        return x.new_full((len(x), 17), -1e9).scatter(
            1, ids, values.masked_fill(empty, -1e9)
        )


def create(k):
    if k == "transformer":
        return ShopTransformer()
    if k == "mlp":
        return nn.Sequential(
            nn.Linear(40, 458),
            nn.ReLU(),
            nn.Linear(458, 418),
            nn.ReLU(),
            nn.Linear(418, 104),
            nn.ReLU(),
            nn.Linear(104, 17),
        )
    raise ValueError(k)


def load(k):
    m = create(k)
    m.load_state_dict(
        torch.load(HERE / (k + ".pt"), map_location="cpu", weights_only=True)
    )
    return m.eval()
