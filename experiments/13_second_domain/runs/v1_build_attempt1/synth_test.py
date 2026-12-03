"""Synthetic stator currents from textbook formulas to exercise current_v1.Net (no data)."""
import math
import sys

import numpy as np
import torch

from current_v1 import Net, FS

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)


def make(state, f, P, s, N, scale, C=3):
    t = np.arange(N) / FS
    fr = f * (1 - s) / P
    out = []
    # three-phase sequences (CUF): healthy inherent 2 %, VU fault 20 %
    cuf = 0.02 if state != "VU" else rng.uniform(0.15, 0.35)
    ph2 = rng.uniform(0, 2 * np.pi)
    # inherent healthy sidebands around -60 dB, ecc. sidebands -58 dB
    brb_l = 10 ** (rng.uniform(-65, -55) / 20)
    ecc = 10 ** (rng.uniform(-62, -56) / 20)
    if state == "BRB":
        brb_l = 10 ** (rng.uniform(-42, -30) / 20)
    if state == "SE":
        ecc = 10 ** (rng.uniform(-42, -32) / 20)
    brb_u = brb_l * rng.uniform(0.3, 1.0)
    for k in range(3):
        th = -2 * np.pi * k / 3
        # nuisances: supply frequency wander (+-0.02 Hz over the window), 0.5 % load-driven
        # amplitude fluctuation at 0.3 Hz, 2nd harmonic at -55 dB
        phase = 2 * np.pi * f * t + 2 * np.pi * 0.02 * np.sin(2 * np.pi * 0.1 * t) / (2 * np.pi * 0.1) + th
        i = (1 + 0.005 * np.sin(2 * np.pi * 0.3 * t)) * np.cos(phase)
        i += 10 ** (-55 / 20) * np.cos(2 * phase + 0.4)
        i += cuf * np.cos(2 * np.pi * f * t - th + ph2)
        i += brb_l * np.cos(2 * np.pi * f * (1 - 2 * s) * t + th + 0.3)
        i += brb_u * np.cos(2 * np.pi * f * (1 + 2 * s) * t + th + 1.1)
        i += ecc * np.cos(2 * np.pi * (f - fr) * t + th + 0.7)
        i += ecc * np.cos(2 * np.pi * (f + fr) * t + th + 2.0)
        i += 0.03 * np.cos(2 * np.pi * 5 * f * t - 5 * th) + 0.02 * np.cos(2 * np.pi * 7 * f * t + 7 * th)
        i += 0.005 * np.cos(2 * np.pi * 3 * f * t)
        i += 10 ** (-60 / 20) * rng.standard_normal(N)  # broadband noise
        out.append(scale * i)
    x = np.stack(out)
    return x[:C]


states = ["H", "BRB", "VU", "SE"]
for C in (3, 1):
    conf = np.zeros((4, 4), int)
    for trial in range(int(sys.argv[2]) if len(sys.argv) > 2 else 10):
        P = int(rng.integers(1, 5))
        rs = rng.uniform(0.01, 0.05)
        f = rng.uniform(15, 60)
        s = rs * rng.uniform(0.5, 1.5) * 50 / max(f, 15) if rng.random() < 0.5 else rs * rng.uniform(0.5, 1.3)
        s = max(s, 0.45 * rs * 50 / f)  # loaded: slip freq >= 0.45 rated
        s = min(s, 0.3)
        N = int(rng.integers(3200, 12801))
        scale = 10 ** rng.uniform(-3, 3)
        net = Net({"P": P, "rated_slip": rs})
        for si, st in enumerate(states):
            x = torch.tensor(make(st, f, P, s, N, scale, C)[None], dtype=torch.float32)
            lg = net(x)[0]
            pred = int(lg.argmax())
            conf[si, pred] += 1
            if pred != si and not (C == 1 and st == "VU"):
                print(f"C={C} miss {st}->{states[pred]} P={P} f={f:.1f} s={s:.3f} 2sf={2*s*f:.2f} N={N} logits={lg.numpy().round(2)}")
    print("C =", C, "confusion rows=true H,BRB,VU,SE\n", conf)
