"""Probe the v1 net's internal z-scores (post LayerNorm) per band, and compare with an
independent exact-amplitude computation. Separate analysis script."""
import numpy as np, torch
from t2w_base import HandNet, fault_orders, FGRID, BANDS, bandpass, WIN, TAPS, POOL, FENV

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
o = fault_orders()

def net_zs(net, x):
    xb = torch.tensor(x[None, None], dtype=torch.float32)
    with torch.no_grad():
        yy = torch.relu(net.fb(xb))
        e = net.pool(net.absum(yy))
        z = torch.relu(net.fourier(e))
        m = z.view(net.K, 1, -1)
        m = torch.nn.functional.max_pool1d(m, 8, 8).view(net.K, net.F)
        zs = net.norm(m)
    return zs.numpy()

def my_zs(x):
    L = (WIN - TAPS + 1) // POOL
    tt = np.arange(L) / FENV
    hann = np.hanning(L)
    out = []
    for lo, hi in BANDS:
        h = bandpass(lo, hi)[::-1]
        b = np.convolve(x, h, mode="valid")[:L * POOL]
        env = np.abs(b).reshape(L, POOL).mean(axis=1) - np.mean(np.abs(b).reshape(L, POOL))
        # note: net subtracts pooled mean; do it exactly
        env2 = np.abs(b).reshape(L, POOL).mean(axis=1)
        env2 = env2 - env2.mean()
        c = hann * np.cos(2 * np.pi * np.outer(FGRID, tt))
        s = hann * np.sin(2 * np.pi * np.outer(FGRID, tt))
        amp = 2 * np.sqrt((c @ env2) ** 2 + (s @ env2) ** 2) / hann.sum()
        out.append((amp - amp.mean()) / (amp.std() + 1e-12))
    return out

freqs = {"BPFO": o["bpfo"], "2BPFO": 2 * o["bpfo"], "BPFI": o["bpfi"], "2BPFI": 2 * o["bpfi"],
         "BSF": o["bsf"], "2BSF": 2 * o["bsf"], "4BSF": 4 * o["bsf"], "1x": 1.0, "2x": 2.0}

for i in (0, 1):
    fr = rpm[i] / 60.0
    net = HandNet(float(rpm[i]))
    zs_net = net_zs(net, X[i])
    zs_my = my_zs(X[i])
    print(f"=== win {i} y={y[i]} rpm={rpm[i]:.0f}")
    for name, ord_ in freqs.items():
        f0 = ord_ * fr
        row = []
        for k, (lo, hi) in enumerate(BANDS):
            idx = np.where(np.abs(FGRID - f0) <= 1.0)[0]
            row.append(f"{lo//1000}-{hi//1000}k: net {zs_net[k][idx].max():+.2f} / my {zs_my[k][idx].max():+.2f}")
        print(f"  {name:6s} {f0:7.2f} Hz | " + " | ".join(row))
