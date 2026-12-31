"""Fine-tune the two action risk predictors. Preserve the latent coordinate system."""

import json
import sys

from torch import nn
from torch.nn import functional as F

from collect import HERE, dump, np, torch

# collect initializes the simulator and JEPA module paths.
from small_net import load
from world import restore

ROOT = HERE / "rollouts"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def status(**changes):
    p = ROOT / "stage.json"
    current = json.loads(p.read_text()) if p.exists() else {}
    dump(p, {**current, **changes})


def risk(f):
    a = f.reshape(-1, 9, 4, 16)
    wall = 1 - (a[:, :, :, :4].amin(-1) * 4).clamp(0, 1)
    prox = a[:, :, :, 10:12].amax(-1)
    jam = wall * (1 - a[:, :, :, 6]) * prox
    value = 0.39 * a[:, :, :, 8] + 0.23 * a[:, :, :, 7] + 0.13 * prox + 0.25 * jam
    return torch.maximum(value.mean(2), a[:, :, 3, 9])


def dataset(paths):
    fields = []
    for path in paths:
        with np.load(path / "samples.npz") as q:
            rec = {k: torch.from_numpy(q[k]) for k in q.files}
        rec["ix"] += sum(len(b["x"]) for b in fields)
        fields.append(rec)
    d = {k: torch.cat([item[k] for item in fields]) for k in fields[0]}
    y = d["y"]
    d["target"] = (y > 0).float() * (1.1 - 0.1 * y)
    target = torch.load(HERE / "target.pt", map_location="cpu", weights_only=True)
    enc = nn.Sequential(
        nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 24), nn.LayerNorm(24)
    )
    enc.load_state_dict(target["encoder"])
    enc.eval().requires_grad_(False)
    f = d.pop("f")
    d["z"] = torch.cat(
        [enc((u - target["mean"]) / target["std"]) for u in f.split(1024)]
    )
    d["risk"] = risk(f)
    return {k:v.to(DEVICE) for k,v in d.items()}


def loss(model, d, idx, kind, training):
    if kind == "temporal":
        logits = model(d["x"][idx], d["h"][idx].float())
        y = d["target"][idx]
        if not training:
            return F.mse_loss(logits.sigmoid(), y)
        return F.binary_cross_entropy_with_logits(logits, y)
    ids = d["ix"][idx]
    z = model.predict(d["x"][ids], d["h"][ids].float(), d["near"][idx])
    y = model.readout(z).squeeze(-1).sigmoid()
    return F.mse_loss(z, d["z"][idx]) + 3 * F.mse_loss(y, d["risk"][idx])


def ids(d, kind):
    return torch.arange(len(d["x" if kind == "temporal" else "ix"]),device=DEVICE)


@torch.no_grad()
def score(model, d, kind):
    model.eval()
    index = ids(d, kind)
    return sum(
        float(loss(model, d, s, kind, False)) * len(s) for s in index.split(512)
    ) / len(index)


def fit(r):
    torch.manual_seed(6020 + r)
    torch.set_num_threads(3)
    print("Platform",sys.platform,"device",DEVICE,torch.cuda.get_device_name() if DEVICE.type=="cuda" else "CPU",flush=True)
    dest = ROOT / f"round-{r}"
    dest.mkdir(exist_ok=True)
    status(
        stage=f"Round {r}   •   Fine-tuning on Well-Rounded rollouts",
        train="Loading observations and action targets",
    )
    valid = dataset([ROOT / "validation"])
    train = dataset(sorted(p for p in ROOT.glob(f"train-{r}-*") if p.is_dir()))
    stats = {"samples": len(train["x"]), "futures": len(train["ix"])}
    stats.update(platform=sys.platform,device=torch.cuda.get_device_name() if DEVICE.type=="cuda" else "CPU")
    updates = 0
    if r > 1:
        updates = json.loads((ROOT / f"round-{r - 1}/metrics.json").read_text())[
            "updates"
        ]
    for kind, loader, lr, epochs in [
        ("temporal", load, 0.00013, 2),
        ("jepa", restore, 0.00028, 3),
    ]:
        model = loader().to(DEVICE)
        stats[kind+"_parameters"]=sum(p.numel() for p in model.parameters())
        if r > 1:
            model.load_state_dict(
                torch.load(
                    ROOT / f"round-{r - 1}" / (kind + ".pt"),
                    map_location="cpu",
                    weights_only=True,
                )
            )
        val = score(model, valid, kind)
        stats[kind] = [val]
        opt = torch.optim.AdamW(model.parameters(), lr=lr / (1 + 0.3 * (r - 1)))
        best = float("inf")
        index = ids(train, kind)
        for ep in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(index),device=DEVICE)
            for j, i in enumerate(order.split(512)):
                opt.zero_grad(set_to_none=True)
                l = loss(model, train, i, kind, True)
                l.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                updates += 1
                if j % 16 == 0:
                    status(
                        train=f"{kind.upper()}   epoch {ep}/{epochs}    {updates:,} optimizer steps",
                        loss=f"Batch loss {l.item():.6f}    Previous validation error {val:.6f}",
                    )
            val = score(model, valid, kind)
            stats[kind].append(val)
            print(r, kind, ep, updates, val, flush=True)
            if val < best:
                best = val
                torch.save({k:v.cpu() for k,v in model.state_dict().items()}, dest / (kind + ".pt"))
    stats["updates"] = updates
    dump(dest / "metrics.json", stats)
    status(
        stage=f"Round {r}   •   Saved both checkpoints",
        train=f"{updates:,} optimizer steps   |   Round {r} validation scores",
        loss=f"Contact MSE {min(stats['temporal'][1:]):.6f}     JEPA objective {min(stats['jepa'][1:]):.6f}",
    )
    return dest


if __name__ == "__main__":
    fit(int(sys.argv[1]))
