"""Frozen policy inference. No future data is loaded for campaigns."""

from bridge import torch, lib, np, AGES
from eval_pair import Controller
import run_shop
import refiner, sys, os, hashlib


class Refined(Controller):
    def __init__(self, save=False):
        super().__init__(True)
        self.network = refiner.restore()
        self.saved = [] if save else None

    def score(self, x, near=None):
        h = (
            torch.stack([self.past[-min(age, len(self.past))] for age in AGES], 1)
            if self.past
            else x[:, None].expand(-1, 5, -1)
        )
        self.past.append(x.clone())
        short = 12 * self.model(x, h).sigmoid()
        context = np.zeros((len(x), 64), "f")
        base = np.zeros((len(x), 10), "f")
        lib.local_summary(context.ctypes.data)
        lib.inspect_base(base.ctypes.data)
        near = torch.from_numpy(context)
        draft = refiner.proposal(torch.from_numpy(base), short)
        z = self.jepa.predict(x, h, near)
        y, risk = self.network(z, draft, x, near, self.jepa.readout)
        correction = 8 * (risk - risk[:, :1])
        if self.saved is not None:
            raw = self.jepa.readout(z).sigmoid().squeeze(-1)
            self.saved.append(
                torch.stack(
                    [
                        draft[0].softmax(-1),
                        (draft[0] - correction[0]).softmax(-1),
                        raw[0],
                        risk[0],
                    ]
                ).numpy()
            )
        return short + correction, risk
