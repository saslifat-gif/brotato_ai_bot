"""Frame history at 24 Hz. Query the past with the current observation, then score nine moves."""

from pathlib import Path
import sys, torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "last-model"
sys.path.insert(0, str(BASE))
from action_transformer import ActionTransformer

AGES = (1, 3, 6, 12, 24)


class MemoryBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(112), nn.Linear(112, 112))
        self.kv = nn.Linear(112, 224)
        self.proj = nn.Linear(112, 112)
        self.ff = nn.Sequential(
            nn.LayerNorm(112), nn.Linear(112, 195), nn.GELU(), nn.Linear(195, 112)
        )

    def forward(self, current, memory):
        b = len(current)
        q = self.q(current).reshape(b, 4, 1, 28)
        kv = self.kv(memory).view(b, len(AGES), 2, 4, 28).permute(2, 0, 3, 1, 4)
        ctx = F.scaled_dot_product_attention(q, kv[0], kv[1])
        x = current + self.proj(ctx.reshape(b, 112))
        return x + self.ff(x)


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = ActionTransformer()
        self.frame = nn.Linear(216, 112)
        self.time = nn.Parameter(torch.randn(1, 5, 112) * 0.02)
        self.blocks = nn.ModuleList([MemoryBlock(), MemoryBlock()])
        self.head = nn.Sequential(nn.LayerNorm(112), nn.Linear(112, 9))

    def forward(self, x, history):
        mem = self.frame(history) + self.time
        z = self.frame(x)
        for block in self.blocks:
            z = block(z, mem)
        return self.local(x) + 0.35 * self.head(z)


def load():
    net = Temporal()
    net.load_state_dict(
        torch.load(HERE / "temporal.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()
