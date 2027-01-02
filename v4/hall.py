"""One offline movement trainer. Rust owns simulation, CUDA owns batched PPO."""
import argparse
import csv
from functools import lru_cache
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().with_name("arena")
OBS = 80
WIDTH = OBS + 4
COLUMNS = ("name hp armor dodge speed regen leech pickup luck slots damage reach "
           "cooldown pellets pierce bullet density enemy_hp enemy_damage enemy_speed "
           "map_size drain flags harvest xp").split()


def roster(path, selection):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, []) != COLUMNS:
            raise ValueError("Expected the arena roster header")
        rows = {}
        for line in reader:
            if len(line) != len(COLUMNS) or not line[0] or line[0] in rows:
                raise ValueError(f"Invalid or duplicate roster entry on line {reader.line_num}")
            rows[line[0]] = list(map(float, line[1:]))
    names = list(rows) if selection == "all" else selection.split(",")
    if not names or len(set(names)) != len(names) or not set(names) <= rows.keys():
        raise ValueError(f"Select all or a comma-separated subset of {list(rows)}")
    params = np.array([rows[k] for k in names], dtype=np.float64)
    if not np.isfinite(params).all():
        raise ValueError("Non-finite profile")
    return names, params


@lru_cache(maxsize=1)
def library():
    target = Path("build/hall").resolve()
    subprocess.run(["cargo", "build", "--release", "--offline", "--locked",
                    "--manifest-path", str(ROOT / "Cargo.toml"), "--target-dir", str(target)],
                   check=True)
    filename = {"win32": "common_arena.dll", "darwin": "libcommon_arena.dylib"}.get(
        sys.platform, "libcommon_arena.so")
    lib = ct.CDLL(str(target / "release" / filename))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.hall_new.argtypes = [ptr, size, size, size, ct.c_uint64, ct.c_uint8, ct.c_uint8, ct.c_uint8]
    lib.hall_new.restype = ptr
    lib.hall_step.argtypes = [ptr, ptr, ptr, size, size]
    lib.hall_step.restype = ct.c_bool
    lib.hall_free.argtypes = [ptr]
    lib.hall_free.restype = None
    return lib


class Arena:
    def __init__(self, lib, profiles, args):
        profiles = np.ascontiguousarray(profiles, dtype=np.float64)
        if profiles.ndim != 2 or profiles.shape[1] != len(COLUMNS) - 1:
            raise ValueError("Expected a two-dimensional array of 24-value profiles")
        self.lib = lib
        self.count = args.envs
        self.rows = torch.empty((self.count, WIDTH), pin_memory=True)
        self.actions = torch.empty(self.count, dtype=torch.uint8, pin_memory=True)
        self.handle = lib.hall_new(profiles.ctypes.data, len(profiles), self.count, args.workers,
                                   args.seed, args.wave, args.danger, args.repeat)
        if not self.handle:
            raise ValueError("Invalid arena parameters or unavailable Rust workers")

    def step(self, actions=None):
        if not self.handle:
            raise RuntimeError("Arena is closed")
        ptr = None
        if actions is not None:
            # D2H synchronization also guarantees the previous H2D read has finished.
            self.actions.copy_(actions)
            ptr = self.actions.data_ptr()
        if not self.lib.hall_step(self.handle, ptr, self.rows.data_ptr(), self.count, WIDTH):
            raise RuntimeError("Arena step failed")
        return self.rows

    def close(self):
        self.lib.hall_free(self.handle)
        self.handle = None


def policy():
    return nn.Sequential(nn.Linear(OBS, 128), nn.SiLU(), nn.Linear(128, 128),
                         nn.SiLU(), nn.Linear(128, 10))


def forward(net, x, amp):
    # No cached low-precision copies across optimizer steps or graph replays.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        y = net(x)
    return y[:, :9].float().log_softmax(1), y[:, 9].float()


@torch.no_grad()
def sampler(net, x, amp, graph, greedy):
    def sample():
        logits, value = forward(net, x, amp)
        # Exponential race avoids a host synchronization for multinomial validation.
        scores = logits if greedy else logits - torch.empty_like(logits).exponential_().log_()
        action = scores.argmax(1)
        return action, logits.gather(1, action[:, None]).squeeze(1), value

    if not graph:
        return sample
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            sample()
    torch.cuda.current_stream().wait_stream(stream)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        output = sample()

    def replay():
        capture.replay()
        return output
    return replay


def gae(rewards, done, values, bootstrap):
    adv = torch.empty_like(values)
    tail = torch.zeros_like(bootstrap)
    for t in reversed(range(len(values))):
        discount = 0.99 * (1 - done[t])
        tail = rewards[t] - values[t] + discount * (bootstrap + 0.95 * tail)
        adv[t] = tail
        bootstrap = values[t]
    return adv


def learn(net, opt, rows, actions, logp, values, amp, epochs):
    with torch.no_grad():
        _, bootstrap = forward(net, rows[-1, :, :OBS], amp)
        adv = gae(rows[1:, :, OBS], rows[1:, :, OBS+1], values, bootstrap)
        returns = (adv + values).flatten()
        adv = ((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)).flatten()
    obs = rows[:-1, :, :OBS].flatten(0, 1)
    act = actions.flatten()
    old = logp.flatten()
    for _ in range(epochs):
        for idx in torch.randperm(len(obs), device="cuda").split(4096):
            lp, v = forward(net, obs[idx], amp)
            ratio = (lp.gather(1, act[idx, None]).squeeze(1) - old[idx]).exp()
            gain = torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
            entropy = -(lp.exp() * lp).sum(1)
            loss = (-gain + 0.5 * (v - returns[idx]).square() - 0.01 * entropy).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
    return loss.detach()


def run(arena, args, names, profiles):
    torch.manual_seed(args.seed)
    amp = torch.cuda.is_bf16_supported() and not args.fp32
    net = policy().cuda()
    if args.weights:
        ck = torch.load(args.weights, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["policy"])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, fused=True)
    shape = (args.steps, args.envs)
    rows = torch.empty((args.steps+1, args.envs, WIDTH), device="cuda")
    actions = torch.empty(shape, dtype=torch.long, device="cuda")
    logp = torch.empty(shape, device="cuda")
    values = torch.empty_like(logp)
    x = torch.zeros((args.envs, OBS), device="cuda")
    sample = sampler(net, x, amp, not args.eager, args.evaluate)
    rows[0].copy_(arena.step())
    config = dict(vars(args), characters=names, gpu=torch.cuda.get_device_name(),
                  precision="bf16" if amp else "fp32", roster_hash=hashlib.sha256(profiles.tobytes()).hexdigest())
    config = json.loads(json.dumps(config, default=str))
    print(json.dumps(config), flush=True)
    torch.cuda.manual_seed(args.seed)
    times = []
    for update in range(1, args.updates+1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for t in range(args.steps):
                x.copy_(rows[t, :, :OBS])
                a, lp, v = sample()
                actions[t].copy_(a)
                logp[t].copy_(lp)
                values[t].copy_(v)
                rows[t+1].copy_(arena.step(a), non_blocking=True)
        loss = None if args.evaluate else learn(net, opt, rows, actions, logp, values, amp, args.epochs)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        times.append(elapsed)
        stats = rows[1:, :, OBS:].cpu().numpy()
        status = stats[:, :, 3]
        result = dict(update=update, decisions=args.envs*args.steps*update,
                      decisions_per_sec=round(args.envs*args.steps/elapsed),
                      loss=None if loss is None else round(loss.item(), 6),
                      reward=round(float(stats[:, :, 0].mean()), 6),
                      deaths=int((status == 1).sum()), waves_cleared=int((status >= 2).sum()),
                      final_waves_cleared=int(((status >= 2) & (stats[:, :, 2] == 20)).sum()))
        print(json.dumps(result, allow_nan=False), flush=True)
        rows[0].copy_(rows[-1])
        if not args.evaluate and (update == args.updates or update % 25 == 0):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            import tempfile
            with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
                torch.save({"policy":net.state_dict(), "config":config, "update":update}, tmp)
            Path(tmp.name).replace(args.out)
    steady = times[1:] or times
    print(json.dumps(dict(steady_decisions_per_sec=round(args.envs*args.steps*len(steady)/sum(steady)),
                          training_seconds=round(sum(times), 3), max_gpu_mb=round(torch.cuda.max_memory_allocated()/1e6))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", default="all", help="all or comma-separated profile names")
    parser.add_argument("--roster", type=Path, default=ROOT / "roster.csv")
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--wave", type=int, default=0, help="Opening wave, 0 samples 1-20 per reset")
    parser.add_argument("--danger", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=281)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--weights", type=Path, help="Initialize from a saved hall policy")
    parser.add_argument("--evaluate", action="store_true", help="Greedy rollouts without updates")
    parser.add_argument("--eager", action="store_true", help="Disable CUDA graph replay for comparison")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("models/hall.pt"))
    args = parser.parse_args(argv)
    names, profiles = roster(args.roster, args.character)
    for key, low, high in [("envs",len(names),4096), ("workers",1,64), ("steps",1,1024),
                           ("wave",0,20), ("danger",0,6), ("repeat",1,12), ("epochs",1,100),
                           ("updates",1,1000000), ("seed",0,2**63-1)]:
        if not low <= getattr(args, key) <= high:
            parser.error(f"{key} must be in {low}..{high}")
    if not args.evaluate and args.out.exists():
        parser.error("Choose a new --out file to preserve your previous checkpoint")
    if not torch.cuda.is_available():
        parser.error("The training hall requires CUDA-enabled PyTorch and an NVIDIA GPU")
    arena = Arena(library(), profiles, args)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        run(arena, args, names, profiles)
    finally:
        arena.close()
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
