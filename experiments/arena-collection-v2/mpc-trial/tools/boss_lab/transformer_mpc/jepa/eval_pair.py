from bridge import torch, ev, lib, AGES, np, load
import os, sys, csv, ctypes, hashlib
from collections import deque


class Controller:
    def __init__(self, enabled):
        self.model = load()
        self.jepa = None
        if enabled:
            from world import restore

            self.jepa = restore()
        self.reset()

    def reset(self):
        self.past = deque(maxlen=24)

    def score(self, x, near=None):
        history = (
            torch.stack([self.past[-min(age, len(self.past))] for age in AGES], 1)
            if self.past
            else x[:, None].expand(-1, 5, -1)
        )
        self.past.append(x.clone())
        short = self.model(x, history).sigmoid() * 12
        if self.jepa is None:
            return short, None
        if near is None:
            context = np.zeros((len(x), 64), "f")
            lib.local_summary(context.ctypes.data)
            near = torch.from_numpy(context)
        risk = self.jepa(x, history, near)
        return short + 8 * (risk - risk.amin(1, keepdim=True)), risk
