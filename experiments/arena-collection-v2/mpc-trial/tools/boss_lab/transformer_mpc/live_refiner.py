"""Two bounded local updates to JEPA's action latents, conditioned on the proposed policy."""

from small_net import torch,load,HERE as J
import numpy as np
ROOT=J.parent
HERE=ROOT/"refine"
from torch import nn
from torch.nn import functional as F
import world, json, time


def proposal(base, short):
    logits = base[:, :9] - short
    logits[:, 0] += torch.where(short[:, 0] > 0.9, 0.0, base[:, 9])
    return logits


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 16))
        self.velocity = nn.Sequential(
            nn.Linear(24 + 24 + 24 + 16 + 5, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 24),
        )
        self.fuse = nn.Sequential(
            nn.Linear(24 + 24 + 5, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        self.register_buffer("identity", torch.eye(9)[:, 0])

    def forward(self, z, draft, x, near, readout):
        p = draft.softmax(-1)
        gap = ((draft - draft.amax(1, keepdim=True)) / 12).clamp(-1, 0)
        context = self.scene(near)[:, None].expand(-1, 9, -1)
        local = x.view(-1, 9, 24)
        y = z
        raw = readout(z).squeeze(-1)
        for step in range(2):
            pooled = (p[:, None] @ y).expand(-1, 9, -1)
            cues = torch.stack(
                (
                    p,
                    gap,
                    raw.sigmoid(),
                    self.identity.expand_as(p),
                    torch.full_like(p, float(step)),
                ),
                -1,
            )
            v = self.velocity(torch.cat((y, pooled, local, context, cues), -1))
            y = y + 0.25 * v.tanh()
        # Correct the frozen risk readout, retaining the original representation.
        fused = (
            readout(y).squeeze(-1)
            + 1.5 * self.fuse(torch.cat((z, y, cues), -1)).squeeze(-1).tanh()
        )
        return y, fused.sigmoid()


def restore():
    module = Refiner()
    module.load_state_dict(
        torch.load(HERE / "refiner.pt", weights_only=True, map_location="cpu")
    )
    return module.eval()
