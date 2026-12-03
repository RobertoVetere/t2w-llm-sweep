"""Separate analysis tool (not part of iter1.py).
Replicates v1's envelope/Fourier/LayerNorm pipeline in numpy and prints z-scores
at physically motivated candidate frequencies for the 6 windows in cases.npz.
Also runs v1's HandNet to validate the replication against report_v1.md.
"""
import numpy as np
import torch
import t2w_base as tb

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
CLASSES = tb.CLASSES

K = len(tb.BANDS)
L = (tb.WIN - tb.TAPS + 1) // tb.POOL
tt = np.arange(L) / tb.FENV
hann = np.hanning(L)
F = len(tb.FGRID)
P = np.zeros((F * tb.NPH, L))
for i, f in enumerate(tb.FGRID):
    for j in range(tb.NPH):
        v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / tb.NPH)
        P[i * tb.NPH + j] = v - v.mean() * hann / hann.mean()
P /= hann.sum()

print(f"L={L} F={F} POOL={tb.POOL} FENV={tb.FENV}")

o = tb.fault_orders()
print("orders:", {k: round(v, 5) for k, v in o.items()})

def env_bands(x):
    Es = np.zeros((K, L))
    for k, (lo, hi) in enumerate(tb.BANDS):
        h = tb.bandpass(lo, hi)
        yk = np.convolve(x, h, mode="valid")          # == torch conv with h[::-1], len WIN-TAPS+1
        Es[k] = np.abs(yk)[: L * tb.POOL].reshape(L, tb.POOL).mean(axis=1)
    return Es

def zscores(x):
    e = env_bands(x)                                   # (K, L)
    z = np.maximum(e @ P.T, 0.0)                       # (K, F*NPH)
    z = z.reshape(K, F, tb.NPH).max(axis=2)            # (K, F)  (magnitudes)
    mu = z.mean(axis=1, keepdims=True)
    sd = z.std(axis=1, keepdims=True)                  # LayerNorm uses biased std
    return (z - mu) / sd                               # (K, F)

def slot(zs, f0):
    """v1-compatible slot value: max over bins within tol, then max over bands."""
    tol = 0.01 * f0 + 1.0
    idx = np.where(np.abs(tb.FGRID - f0) <= tol)[0]
    if len(idx) == 0:
        return 0.0
    return zs[:, idx].max()

# candidate lines as multiples of shaft frequency (orders)
cand = [("1x shaft", 1.0), ("2x shaft", 2.0), ("3x shaft", 3.0),
        ("FTF", o["ftf"]),
        ("BPFO", o["bpfo"]), ("2BPFO", 2 * o["bpfo"]),
        ("BPFI", o["bpfi"]), ("2BPFI", 2 * o["bpfi"]),
        ("BPFI-1x", o["bpfi"] - 1.0), ("BPFI-2x", o["bpfi"] - 2.0),
        ("BPFI+1x", o["bpfi"] + 1.0), ("BPFO-1x", o["bpfo"] - 1.0),
        ("BSF", o["bsf"]), ("2BSF", 2 * o["bsf"]), ("4BSF", 4 * o["bsf"])]

ZS = [zscores(X[i]) for i in range(len(X))]

print("\n=== z-score (max over bands, v1 slot convention) at candidate lines ===")
hdr = f"{'line':>10s}" + "".join(f"{'w%d y=%s rpm=%d' % (i, y[i], int(rpm[i])):>22s}" for i in range(len(X)))
print(hdr)
for name, mult in cand:
    row = f"{name:>10s}"
    for i in range(len(X)):
        f0 = mult * rpm[i] / 60.0
        row += f"{slot(ZS[i], f0):>22.2f}"
    print(row)

print("\n=== top-5 z peaks per window per band ===")
for i in range(len(X)):
    fr = rpm[i] / 60.0
    print(f"\nwindow {i}  true={y[i]}  rpm={int(rpm[i])}  fr={fr:.3f} Hz")
    for k in range(K):
        top = np.argsort(ZS[i][k])[::-1][:5]
        loc = ", ".join(f"{tb.FGRID[j]:.0f}Hz(z={ZS[i][k][j]:.1f})" for j in top)
        print(f"  band {k} {tb.BANDS[k][0]:>5d}-{tb.BANDS[k][1]:>5d}: {loc}")

print("\n=== v1 logits (validation vs report_v1.md) ===")
for i in range(len(X)):
    net = tb.HandNet(int(rpm[i]))
    with torch.no_grad():
        out = net(torch.tensor(X[i:i+1], dtype=torch.float32))
    print(f"window {i} true={y[i]} rpm={int(rpm[i])}: " +
          " ".join(f"{c}={v:.2f}" for c, v in zip(CLASSES, out[0].tolist())))
    pred = CLASSES[int(out.argmax())]
    print(f"   -> v1 predicts {pred}")
