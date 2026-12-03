"""Diagnostic v6: (a) find why my numpy v1-replica differs from torch m; (b) band scan."""
import numpy as np
import torch, torch.nn as nn
import sys
sys.path.insert(0, ".")
import t2w_base as tb
from t2w_base import fault_orders, bandpass, FS, WIN, POOL, FGRID, NPH

o = fault_orders()
data = np.load("cases.npz")
X = data["X"].astype(np.float64)
rpms = data["rpm"]
F = len(FGRID)
L = (WIN - 255 + 1) // POOL
tt = np.arange(L) / (FS / POOL)
hann = np.hanning(L)

def v1_spectra_npy(x, lo, hi):
    h = bandpass(lo, hi, 255)[::-1]
    a = np.abs(np.convolve(x, h, mode="valid"))[: L * POOL]
    e = a.reshape(L, POOL).mean(1)
    m = np.zeros(F)
    for i, f in enumerate(FGRID):
        c = np.zeros(NPH)
        for j in range(NPH):
            v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
            c[j] = (v - v.mean() * hann / hann.mean()) @ e
        m[i] = max(c.max() / hann.sum(), 0.0)
    return m

def torch_m(x, rpm, lo, hi):
    net = tb.HandNet(float(rpm))
    with torch.no_grad():
        xb = torch.tensor(x.astype(np.float32), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        yv = torch.relu(net.fb(xb))
        e = net.pool(net.absum(yv))
        z = torch.relu(net.fourier(e))
        B_, K, _ = z.shape
        m = z.view(B_ * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B_, K, net.F)
    # map band index
    order = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
    k = order.index((lo, hi))
    return m[0, k].numpy()

print("=== (a) numpy vs torch m comparison (w0) ===")
x = X[0]
for (lo, hi) in [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]:
    mn = v1_spectra_npy(x, lo, hi)
    mt = torch_m(x, 1750.0, lo, hi)
    ratio = mn / (mt + 1e-12)
    print(f"band {lo}-{hi}: max|diff|={np.abs(mn-mt).max():.6f}  ratio min/med/max = "
          f"{np.percentile(ratio[mt>1e-9],1):.4f} / {np.median(ratio[mt>1e-9]):.4f} / "
          f"{np.percentile(ratio[mt>1e-9],99):.4f}  (npy max={mn.max():.5f} torch max={mt.max():.5f})")

# check the envelope step itself
h = bandpass(1000, 3000, 255)
a_npy = np.abs(np.convolve(x, h[::-1], mode="valid"))
net = tb.HandNet(1750.0)
with torch.no_grad():
    xb = torch.tensor(x.astype(np.float32), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    yv = torch.relu(net.fb(xb))
    e_t = net.pool(net.absum(yv))
    a_t = torch.relu(net.fb(xb)[:, 0]).numpy().ravel() + torch.relu(net.fb(xb)[:, 1]).numpy().ravel()
print("envelope |.| pre-pool: max diff =", np.abs(a_npy - a_t[:len(a_npy)]).max(),
      " lens:", len(a_npy), len(a_t))
print("post-pool e: max diff =",
      np.abs(a_npy[:L*POOL].reshape(L, POOL).mean(1) - e_t[0, 0].numpy()).max())
