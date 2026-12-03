"""analysis2: per-band z at candidate lines + exact v1 logits for validation."""
import numpy as np
import torch
import t2w_base as tb

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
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

o = tb.fault_orders()

def zscores(x):
    Es = np.zeros((K, L))
    for k, (lo, hi) in enumerate(tb.BANDS):
        h = tb.bandpass(lo, hi)
        yk = np.convolve(x, h, mode="valid")
        Es[k] = np.abs(yk)[: L * tb.POOL].reshape(L, tb.POOL).mean(axis=1)
    z = np.maximum(Es @ P.T, 0.0).reshape(K, F, tb.NPH).max(axis=2)
    return (z - z.mean(axis=1, keepdims=True)) / z.std(axis=1, keepdims=True)

def slot_b(zs, f0):
    """per-band slot max (K,)."""
    tol = 0.01 * f0 + 1.0
    idx = np.where(np.abs(tb.FGRID - f0) <= tol)[0]
    if len(idx) == 0:
        return np.zeros(K)
    return zs[:, idx].max(axis=1)

lines = [("1x", 1.0), ("2x", 2.0), ("BPFO", o["bpfo"]), ("2BPFO", 2 * o["bpfo"]),
         ("BPFI", o["bpfi"]), ("2BPFI", 2 * o["bpfi"]),
         ("BPFI-1x", o["bpfi"] - 1.0), ("BPFI-2x", o["bpfi"] - 2.0),
         ("BPFI+1x", o["bpfi"] + 1.0),
         ("BSF", o["bsf"]), ("2BSF", 2 * o["bsf"]), ("4BSF", 4 * o["bsf"]), ("FTF", o["ftf"])]

print("v1 logits validation:")
for i in range(len(X)):
    net = tb.HandNet(int(rpm[i]))
    with torch.no_grad():
        out = net(torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1))
    print(f"w{i} true={y[i]} rpm={int(rpm[i])}: " +
          " ".join(f"{c}={v:.3f}" for c, v in zip(tb.CLASSES, out[0].tolist())))

print("\nper-band slot z (rows=windows, cols=bands 0..4):")
for name, mult in lines:
    print(f"\nline {name} (order {mult:.4f}):")
    for i in range(len(X)):
        f0 = mult * rpm[i] / 60.0
        sb = slot_b(zscores(X[i]), f0)
        print(f"  w{i} y={y[i]} rpm={int(rpm[i])}: " + " ".join(f"{v:6.2f}" for v in sb) +
              f"   maxB={sb.max():6.2f}")

# B / OR network scores per band (v1 weights)
print("\nv1 B/OR scores (per band, then max):")
for i in range(len(X)):
    fr = rpm[i] / 60.0
    zs = zscores(X[i])
    sb = {name: slot_b(zs, mult * fr) for name, mult in lines}
    B = np.maximum(0.4 * sb["2BSF"] + 0.4 * sb["4BSF"] + 0.2 * sb["BSF"])
    Bb = 0.4 * sb["2BSF"] + 0.4 * sb["4BSF"] + 0.2 * sb["BSF"]
    ORb = 0.5 * sb["BPFO"] + 0.5 * sb["2BPFO"]
    print(f"w{i} y={y[i]}: B=" + " ".join(f"{v:5.2f}" for v in Bb) + f" max={Bb.max():.2f} | "
          f"OR=" + " ".join(f"{v:5.2f}" for v in ORb) + f" max={ORb.max():.2f}")
