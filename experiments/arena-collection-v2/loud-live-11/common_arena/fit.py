"""Estimate the command delay using only the calibration partition."""
from statistics import mean
from math import hypot
from .motion import path, xy
from .records import windows, CALIBRATE, TRAIN, elapsed


def fit():
    assert set(CALIBRATE) <= set(TRAIN)
    errors = {i: [] for i in range(16, 53, 2)}
    for m in CALIBRATE:
        count = 0
        for frames in windows(m):
            count += 1
            for f, g in zip(frames, frames[1:]):
                tx, ty = xy(g["player"])
                for ms in errors:
                    dt = elapsed(f, g)
                    _, _, _, x, y, _, _ = list(path(f, f["applied"], max(0, dt-ms/1000), dt))[-1]
                    errors[ms].append(hypot(x-tx, y-ty))
        print(m, count)
    return {i: round(mean(e), 4) for i, e in errors.items()}


if __name__ == "__main__":
    print(fit())
