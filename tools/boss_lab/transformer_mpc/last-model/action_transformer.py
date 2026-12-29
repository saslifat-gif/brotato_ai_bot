"""Action-token Transformer. Each move carries six forecast intervals of four risk features."""

from pathlib import Path
import time, json
import torch
from torch import nn
import numpy as np

ROOT = Path(__file__).resolve().parent


class ActionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(24, 48)
        self.direction = nn.Parameter(torch.randn(1, 9, 48) * 0.02)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    48, 4, 96, 0.0, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 1))

    def forward(self, x):
        x = self.embed(x.reshape(-1, 9, 24)) + self.direction
        for layer in self.layers:
            x = layer(x)
        return self.head(x).squeeze(-1)
