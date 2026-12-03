"""Synthetic physics sanity check (separate script, self-generated signals).

Create a bearing-like signal: band-limited noise bursts (resonance at ~4.2 kHz)
excited periodically at a chosen fault rate, plus a healthy rotating-machine
component (1x/2x shaft tones). Verify each detector fires only at its own
signature frequency, and that IR does not mask B / OR (and vice versa).
"""
import numpy as np
import torch
import t2w_base as T
import iter1

rng = np.random.default_rng(0)
FS, WIN = T.FS, T.WIN
o = T.fault_orders()
rpm = 1730.0
fr = rpm / 60.0
LB = 960  # 0.02 s burst length


def burst_train(f_rate, res=4200.0, depth=1.0):
    """Decaying sinusoid bursts at res Hz, every 1/(f_rate*fr) (classic local-
    fault signature), plus 1x/2x shaft tones of a healthy machine."""
    t = np.arange(WIN) / FS
    x = 0.3 * np.sin(2 * np.pi * 1.0 * fr * t) + 0.2 * np.sin(2 * np.pi * 2.0 * fr * t)
    f0 = f_rate * fr
    step = max(1, int(round(FS / f0)))
    tt = np.arange(LB) / FS
    b = depth * np.exp(-tt / 0.002) * np.sin(2 * np.pi * res * tt)
    for i0 in range(0, WIN - LB, step):
        x[i0:i0 + LB] += b
    return x + 0.05 * rng.standard_normal(WIN)


net = iter1.Net(rpm)
cases = [
    ("healthy (1x+2x only)", None),
    ("IR  : f = 1*BPFI", 1 * o["bpfi"]),
    ("IR  : f = 2*BPFI", 2 * o["bpfi"]),
    ("B   : f = 2*BSF", 2 * o["bsf"]),
    ("B   : f = 4*BSF", 4 * o["bsf"]),
    ("B   : f = 1*BSF", 1 * o["bsf"]),
    ("OR  : f = 1*BPFO", 1 * o["bpfo"]),
    ("OR  : f = 2*BPFO", 2 * o["bpfo"]),
    ("load: f = 2*shaft", 2.0),
]
CLS = ["Normal", "IR", "B", "OR"]
for name, f in cases:
    x = np.zeros(WIN) if f is None else burst_train(f)
    out = net(torch.tensor(x, dtype=torch.float32).view(1, 1, WIN))[0]
    pred = CLS[int(out.argmax())]
    print(f"{name:24s} logits N/IR/B/OR = "
          + " ".join(f"{v:6.2f}" for v in out.tolist()) + f"  -> {pred}")
