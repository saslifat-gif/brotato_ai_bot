"""Split by campaign, keep the highest validation top-1 checkpoint."""

import time, gzip, json, sys, torch, numpy as np
from policy import Trader, arrays, encode, ids, POOL_SHA, HERE, ROLES
from torch.nn import functional as F

torch.set_num_threads(1)
torch.manual_seed(9823)
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")


def dataset(paths):
    parts = [[], [], []]
    seen = set()
    for p in paths:
        for line in gzip.open(p, "rt"):
            seed, records = json.loads(line)
            assert seed not in seen
            seen.add(seed)
            part = seed % 16
            parts[0 if part < 14 else part - 13].extend(records)
    print("campaigns", len(seen), "train/dev/test", list(map(len, parts)), flush=True)
    for data in parts:
        arr = arrays(len(data))
        y = np.empty(len(data), dtype="int64")
        for i, (row, j) in enumerate(data):
            encode(row, arr, i)
            assert arr[-1][i, j]
            y[i] = j
        yield tuple(torch.from_numpy(x).to(device) for x in (*arr, y))


@torch.inference_mode()
def evaluate(net, d):
    net.eval()
    pred = torch.cat(
        [net(*batch).argmax(1) for batch in zip(*(x.split(512) for x in d[:-1]))]
    )
    ok = pred.eq(d[-1])
    role = d[1][torch.arange(len(ok), device=device), d[-1], :7].argmax(-1)
    return {
        "top1": ok.float().mean().item(),
        "correct": ok.sum().item(),
        "count": len(ok),
        "by_role": {
            k: [(ok & (role == i)).sum().item(), (role == i).sum().item()]
            for i, k in enumerate(ROLES)
        },
    }


def main():
    start = time.time()
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    net = Trader().to(device)
    info = {
        "params": sum(p.numel() for p in net.parameters()),
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "epochs": epochs,
        "history": [],
    }
    print(info, flush=True)
    train, dev, test = dataset(
        [HERE / "data830000.jsonl.gz", HERE / "data840000.jsonl.gz"]
    )
    info["sizes"] = [len(x[0]) for x in [train, dev, test]]
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0007, weight_decay=0.02, fused=device == "cuda"
    )
    batch = 384
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.0008,
        epochs=epochs,
        steps_per_epoch=(len(train[0]) + batch - 1) // batch,
        pct_start=0.12,
    )
    best = -1
    for ep in range(epochs):
        net.train()
        loss_sum = torch.zeros((), device=device)
        for ix in torch.randperm(len(train[0]), device=device).split(batch):
            *x, y = [z[ix] for z in train]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"
            ):
                logits = net(*x)
                loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            loss_sum += loss.detach() * len(ix)
        acc = evaluate(net, dev)["top1"]
        row = dict(
            epoch=ep + 1,
            loss=loss_sum.item() / len(train[0]),
            validation=acc,
            seconds=round(time.time() - start, 1),
        )
        info["history"].append(row)
        print(row, flush=True)
        if acc > best:
            best = acc
            info["best_epoch"] = ep + 1
            torch.save(
                {
                    "pool": POOL_SHA,
                    "ids": ids,
                    "model": net.state_dict(),
                    "epoch": ep + 1,
                },
                HERE / "bull_shop.pt",
            )
    net.load_state_dict(
        torch.load(HERE / "bull_shop.pt", weights_only=True, map_location=device)[
            "model"
        ]
    )
    info["test"] = evaluate(net, test)
    print("test", info["test"], flush=True)
    (HERE / "learning.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
