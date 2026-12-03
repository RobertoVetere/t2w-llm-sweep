"""Synthetic formula-based signals to exercise current_v1.Net (no data; sanity test only)."""
import math
import numpy as np
import torch
from current_v1 import Net, FS

rng = np.random.default_rng(0)
CLS = ["H", "BRB", "VU", "SE"]


def make(cls, f, P, s, N, scale, noise_db=-70.0, C=3):
    t = np.arange(N) / FS
    fr = f * (1 - s) / P
    ph = [0, -2 * np.pi / 3, 2 * np.pi / 3]
    comps = []  # (freq, rel amplitude, sequence +1/-1)
    comps += [(f, 1.0, 1)]
    comps += [(5 * f, 0.03, -1), (7 * f, 0.02, 1)]  # supply harmonics
    neg = 0.02  # inherent unbalance
    lsb = 10 ** (-56 / 20); usb = 10 ** (-60 / 20)  # inherent cage asymmetry
    ecc = 10 ** (-56 / 20)  # inherent eccentricity
    if cls == "BRB":
        lsb, usb = 10 ** (-38 / 20), 10 ** (-42 / 20)
    if cls == "VU":
        neg = 0.12
    if cls == "SE":
        ecc = 10 ** (-40 / 20)
    comps += [(f * (1 - 2 * s), lsb, 1), (f * (1 + 2 * s), usb, 1)]
    comps += [(f - fr, ecc, 1), (f + fr, ecc, 1)]
    if neg:
        comps += [(f, neg, -1)]
    x = np.zeros((3, N))
    for fq, a, seq in comps:
        p0 = rng.uniform(0, 2 * np.pi)
        for k in range(3):
            x[k] += a * np.cos(2 * np.pi * abs(fq) * t + p0 + seq * ph[k] * np.sign(fq))
    x += 10 ** (noise_db / 20) * rng.standard_normal(x.shape) * math.sqrt(N / 2) / math.sqrt(N / 2)
    x += 0.3 * rng.standard_normal((3, 1))  # dc offsets
    x *= scale
    return x[:C] if C == 3 else x[:1]


def run(C, trials=40):
    conf = np.zeros((4, 4), int)
    for _ in range(trials):
        P = int(rng.integers(1, 5))
        f = float(rng.choice([rng.uniform(15, 60), 50.0, 60.0]))
        rs = rng.uniform(0.015, 0.05)
        # slip frequency s*f is set by torque (V/f control): s = rs*f_base*load/f
        s = rs * float(rng.choice([50.0, 60.0])) * rng.uniform(0.6, 1.3) / f
        N = int(rng.integers(3200, 12801))
        scale = 10 ** rng.uniform(-3, 3)
        for ci, c in enumerate(CLS):
            x = make(c, f, P, s, N, scale, C=C)
            net = Net({"P": P, "rated_slip": rs})
            lg = net(torch.tensor(x[None], dtype=torch.float32))
            conf[ci, int(lg.argmax())] += 1
    print(f"C={C} confusion (rows true H,BRB,VU,SE):\n{conf}")


if __name__ == "__main__":
    # quick single check
    x = make("BRB", 50, 2, 0.03, 6400, 5.0)
    net = Net({"P": 2, "rated_slip": 0.03})
    print(net(torch.tensor(x[None], dtype=torch.float32)))
    run(3); run(1)
