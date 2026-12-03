"""Synthetic sanity check (separate analysis script; no fitting, no case data).

Builds healthy signals + synthetic bearing faults (impulse trains at the
characteristic rates) and checks which class iter1.Net declares as the fault
severity grows.  Purpose: confirm the OR detector is physically meaningful
(detects BPFO-family faults, not IR/B lines) and that TAU=3 sits in a sane
place, i.e. Normal at low severity, correct fault class at higher severity.
"""
import numpy as np
import torch
import t2w_base as tb
import iter1

FS, WIN = tb.FS, tb.WIN
names = tb.CLASSES
rng = np.random.default_rng(0)
fr = 1750 / 60.0
o = tb.fault_orders()
t = np.arange(WIN) / FS


def healthy(seed):
    g = np.random.default_rng(seed)
    x = np.zeros(WIN)
    for k, ord_ in enumerate([1, 2, 3, 4, 5, 8, 16, 32]):
        x += g.uniform(0.03, 0.25) * np.sin(2 * np.pi * ord_ * fr * t + g.uniform(0, 6.28))
    x += g.normal(0, 0.05, WIN)
    return x


def ring(tau, f0, f1):
    """contact impact: damped ring at f0 + a 2nd partial at f1 (gives harmonics
    of the repetition rate in the envelope)."""
    tau = np.atleast_1d(tau)
    y = np.zeros(WIN)
    for f in (f0, f1):
        m = tau >= 0
        y[m] += np.exp(-40 * tau[m]) * np.sin(2 * np.pi * f * tau[m])
    return y


def with_fault(kind, A, seed=1):
    x = healthy(seed)
    if kind == "OR":      # stationary ring: pure rate BPFO, no shaft sidebands
        f = o["bpfo"] * fr
        for tk in np.arange(0, WIN / FS, 1 / f):
            x += A * ring(t - tk, 5200, 8600)
    elif kind == "IR":    # rotating ring: rate BPFI, amplitude modulated at fr
        f = o["bpfi"] * fr
        for tk in np.arange(0, WIN / FS, 1 / f):
            amp = 1 + 0.6 * np.cos(2 * np.pi * fr * tk)
            x += A * amp * ring(t - tk, 5200, 8600)
    elif kind == "B":     # spinning ball: rate BSF
        f = o["bsf"] * fr
        for tk in np.arange(0, WIN / FS, 1 / f):
            x += A * ring(t - tk, 5200, 8600)
    return x


for kind in ["normal", "OR", "IR", "B"]:
    row = []
    for A in [0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]:
        if kind == "normal":
            x = healthy(2)
        else:
            x = with_fault(kind, A)
        xb = torch.tensor(x, dtype=torch.float32).view(1, 1, WIN)
        out, sc = iter1.Net(1750.0)(xb, return_scores=True)
        row.append(f"{names[int(out[0].argmax())]:>6s}(OR={sc[0, 2].item():5.2f})")
    print(f"{kind:6s} A={'' if kind=='normal' else ''}" + "  |  ".join(row))
