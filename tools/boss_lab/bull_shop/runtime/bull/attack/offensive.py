"""Learn an action-conditioned attack embedding as a residual over per-action Bull averages."""

from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

D = Path(__file__).resolve().parent


class Offensive(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Linear(48 + 64, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU()
        )
        self.register_buffer("actions", torch.eye(9))
        self.predictor = nn.Sequential(
            nn.Linear(96 + 24 + 24 + 9, 128),
            nn.SiLU(),
            nn.Linear(128, 80),
            nn.SiLU(),
            nn.Linear(80, 16),
        )
        self.decoder = nn.Sequential(nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 32))
        self.register_buffer("mean", torch.zeros(9, 32))
        self.register_buffer("std", torch.ones(32))

    def predict(self, z, x, near, guns):
        c = self.context(torch.cat((near, guns), -1))
        a = torch.cat(
            (
                c[:, None].expand(-1, 9, -1),
                z,
                x.reshape(-1, 9, 24),
                self.actions.expand(len(x), -1, -1),
            ),
            -1,
        )
        return self.predictor(a)

    def forward(self, z, x, near, guns):
        emb = self.predict(z, x, near, guns)
        return (self.decoder(emb) * self.std + self.mean).clamp(0, 1)


def load():
    net = Offensive()
    net.load_state_dict(
        torch.load(D / "attack.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


def data(which):
    parts = []
    for i in which:
        with np.load(D / f"work/learn{i}/data.npz") as d:
            parts.append(
                [torch.from_numpy(d[k]) for k in ("z", "x", "near", "guns", "future")]
            )
    return [torch.cat(row) for row in zip(*parts)]


def train():
    torch.manual_seed(708)
    torch.set_num_threads(3)
    model = Offensive()
    *xs, f = data(range(3))
    *vx, vf = data([3])
    enc = nn.Sequential(
        nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 16), nn.LayerNorm(16)
    )
    model.mean.copy_(f.mean(0))
    (D / "average.json").write_text(json.dumps(model.mean.tolist()) + "\n")
    flat = (f - model.mean).flatten(0, 1)
    model.std.copy_(flat.std(0).clamp_min(0.08))
    flat = flat / model.std
    opt = torch.optim.AdamW([*enc.parameters(), *model.decoder.parameters()], lr=0.003)
    for epoch in range(5):
        for i in torch.randperm(len(flat)).split(2048):
            loss = F.mse_loss(model.decoder(enc(flat[i])), flat[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print("target", epoch + 1, loss.item(), flush=True)
    enc.requires_grad_(False).eval()
    model.decoder.requires_grad_(False)
    z = enc(flat).reshape(len(f), 9, 16)
    vz = enc((vf - model.mean) / model.std)
    opt = torch.optim.AdamW(
        [*model.context.parameters(), *model.predictor.parameters()], lr=0.0025
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00015)
    best = float("inf")
    for epoch in range(12):
        for i in torch.randperm(len(f)).split(512):
            p = model.predict(*(a[i] for a in xs))
            y = model.decoder(p)
            loss = F.mse_loss(p, z[i]) + 0.4 * F.mse_loss(
                y, (f[i] - model.mean) / model.std
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        with torch.no_grad():
            v = torch.cat(
                [
                    model.predict(*(a[i] for a in vx))
                    for i in torch.arange(len(vf)).split(512)
                ]
            )
            err = F.mse_loss(v, vz).item()
            pred = (model.decoder(v) * model.std + model.mean).clamp(0, 1)
            print("epoch", epoch + 1, "validation", err, flush=True)
            if err < best:
                best = err
                torch.save(model.state_dict(), D / "attack.pt")
                fixed = model.mean.expand_as(vf)
                mse = lambda a, b: float((a - b).square().mean())
                report = dict(
                    epoch=epoch + 1,
                    states=len(f),
                    validation=len(vf),
                    parameters=sum(p.numel() for p in model.parameters()),
                    latent_mse=err,
                    constant_mse=mse(vz, z.mean((0, 1))),
                    outcome_mse=mse(pred, vf),
                    fixed_outcome_mse=mse(fixed, vf),
                    direction_mse=mse(
                        pred - pred.mean(1, keepdim=True), vf - vf.mean(1, keepdim=True)
                    ),
                    fixed_direction_mse=mse(
                        fixed - fixed.mean(1, keepdim=True),
                        vf - vf.mean(1, keepdim=True),
                    ),
                    kill_mse=mse(pred[:, :, 25] * 12, vf[:, :, 25] * 12),
                    fixed_kill_mse=mse(fixed[:, :, 25] * 12, vf[:, :, 25] * 12),
                    contact_mse=mse(pred[:, :, 29], vf[:, :, 29]),
                    fixed_contact_mse=mse(fixed[:, :, 29], vf[:, :, 29]),
                )
                (D / "fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    train()
