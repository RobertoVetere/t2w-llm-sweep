"""Analysis (separate from iter1.py, allowed to use cases.npz).

Replicates v1's HandNet envelope pipeline in numpy so we can inspect the
per-band z-scores at candidate outer-race frequencies, and confirm that the
replication matches report_v1.md numbers.
"""
import numpy as np
import torch
import t2w_base as tb

FS = tb.FS; WIN = tb.WIN; TAPS = tb.TAPS; POOL = tb.POOL
BANDS = tb.BANDS; FGRID = tb.FGRID; NPH = tb.NPH; TAU = tb.TAU
L = (WIN - TAPS + 1) // POOL
tt = np.arange(L) / tb.FENV
hann = np.hanning(L)
F = len(FGRID)
P = np.zeros((F * NPH, L))
for i, f in enumerate(FGRID):
    for j in range(NPH):
        v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
        P[i * NPH + j] = v - v.mean() * hann / hann.mean()
P /= hann.sum()

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
CL = tb.CLASSES
o = tb.fault_orders()
print("fault orders:", {k: round(v, 4) for k, v in o.items()})
print("cases:", [(i, CL[y[i]], int(rpm[i])) for i in range(len(X))])

def envelope_bands(x):
    e = np.zeros((len(BANDS), L))
    for k, (lo, hi) in enumerate(BANDS):
        h = tb.bandpass(lo, hi)[::-1]
        yc = np.correlate(x, h, mode="valid")      # == torch conv1d (correlation)
        e[k] = np.abs(yc)[:POOL * L].reshape(L, POOL).mean(axis=1)
    return e

def pipeline(x):
    e = envelope_bands(x)                          # (K, L)
    m = np.einsum('jl,kl->kj', P, e).reshape(len(BANDS), F, NPH)
    m = m.clip(min=0).max(axis=2)                  # (K, F), module approx
    z = (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-5)
    return z

def z_at(zmap, f0, tol):
    idx = np.where(np.abs(FGRID - f0) <= tol)[0]
    return zmap[:, idx].max(axis=(0, 1)) if idx.size else float("nan")

# ---- 1) sanity: replicate v1 logits -------------------------------------
for i in range(len(X)):
    net = tb.HandNet(float(rpm[i]))
    with torch.no_grad():
        out, sc = net(torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1), return_scores=True)
    print(f"case {i} true={CL[y[i]]:6s} rpm={int(rpm[i])}  v1 logits N/IR/B/OR = "
          + " / ".join(f"{v:.2f}" for v in out.numpy()[0]))

# ---- 2) per-case z-map at candidate frequencies (max over all bands) -----
print("\nz-scores (max over all bands, max over slot bins) at candidate freqs:")
hdr = ["case", "true", "rpm", "BPFO", "2BPFO", "3BPFO", "BPFO-1x", "BPFO+1x", "BPFI", "2BPFI", "BSF", "2BSF", "1xsh"]
print("  " + "  ".join(f"{h:>8s}" for h in hdr))
for i in range(len(X)):
    fr = rpm[i] / 60.0
    zmap = pipeline(X[i])
    mults = [o["bpfo"], 2*o["bpfo"], 3*o["bpfo"],
             o["bpfo"]-1, o["bpfo"]+1,
             o["bpfi"], 2*o["bpfi"], o["bsf"], 2*o["bsf"], 1.0]
    row = [f"{i}", CL[y[i]], f"{int(rpm[i])}"]
    for mult in mults:
        f0 = mult * fr
        tol = 0.01*f0 + 1.0
        row.append(f"{z_at(zmap, f0, tol):8.2f}")
    print("  "  + "  ".join(f"{r:>8s}" for r in row))

# ---- 3) top envelope bins per band for the OR window ---------------------
i = int(np.where(y == 3)[0][0])
zmap = pipeline(X[i])
print(f"\nOR window (case {i}, rpm={int(rpm[i])}): top-8 z bins per band")
for k, (lo, hi) in enumerate(BANDS):
    top = np.argsort(zmap[k])[::-1][:8]
    s = ", ".join(f"{FGRID[j]:.0f}Hz:{zmap[k, j]:.1f}" for j in top)
    print(f"  {lo:5d}-{hi:5d} Hz: {s}")

i0 = 1
zmap0 = pipeline(X[i0])
print(f"\nNormal window (case {i0}, rpm={int(rpm[i0])}): top-8 z bins per band")
for k, (lo, hi) in enumerate(BANDS):
    top = np.argsort(zmap0[k])[::-1][:8]
    s = ", ".join(f"{FGRID[j]:.0f}Hz:{zmap0[k, j]:.1f}" for j in top)
    print(f"  {lo:5d}-{hi:5d} Hz: {s}")

# ---- 4) per-band z at BPFO / 2BPFO / 3BPFO for every window -------------
print("\nPer-band z at BPFO / 2BPFO / 3BPFO (bands 1k-3k, 3k-6k, 6k-10k, 10k-16k, 16k-22k):")
for i in range(len(X)):
    fr = rpm[i] / 60.0
    zmap = pipeline(X[i])
    line = []
    for mult in (1, 2, 3):
        f0 = mult * o["bpfo"] * fr
        tol = 0.01*f0 + 1.0
        idx = np.where(np.abs(FGRID - f0) <= tol)[0]
        line.append(" ".join(f"{zmap[k, idx].max():6.2f}" for k in range(len(BANDS))))
    print(f"  case {i} {CL[y[i]]:6s}: BPFO  [{line[0]}]  2BPFO [{line[1]}]  3BPFO [{line[2]}]")

# ---- 5) per-band z at the OR sideband candidates BPFO+-1x shaft ----------
print("\nPer-band z at BPFO-1x, BPFO+1x (same band layout):")
for i in range(len(X)):
    fr = rpm[i] / 60.0
    zmap = pipeline(X[i])
    line = []
    for mult in (o["bpfo"]-1, o["bpfo"]+1):
        f0 = mult * fr
        tol = 0.01*f0 + 1.0
        idx = np.where(np.abs(FGRID - f0) <= tol)[0]
        line.append(" ".join(f"{zmap[k, idx].max():6.2f}" for k in range(len(BANDS))))
    print(f"  case {i} {CL[y[i]]:6s}: BPFO-1x [{line[0]}]  BPFO+1x [{line[1]}]")
