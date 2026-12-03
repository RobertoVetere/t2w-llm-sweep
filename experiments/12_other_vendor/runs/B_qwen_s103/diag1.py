"""Diagnostic v2: envelope spectra with proper band-pass filters (t2w_base.bandpass)."""
import numpy as np
import sys
sys.path.insert(0, ".")
from t2w_base import fault_orders, bandpass, FS

o = fault_orders()
print("orders:", {k: round(v, 4) for k, v in o.items()})

data = np.load("cases.npz")
X = data["X"].astype(np.float64)
y = data["y"]
rpms = data["rpm"]
print("y:", y, " rpms:", rpms)

BANDS = [(1000, 3000), (1500, 4000), (2000, 4000), (2500, 5000), (3000, 6000),
         (4000, 8000), (5000, 8000), (6000, 10000)]

def envspec(x, lo, hi):
    h = bandpass(lo, hi, n=255)
    H = np.fft.rfft(h, 24000)
    a = np.abs(np.fft.irfft(np.fft.rfft(x) * H))
    P = np.abs(np.fft.rfft(a)) ** 2 / len(x)
    f = np.arange(len(P)) * FS / len(x)
    return f, P

def zref(P, f, f0, mode="med"):
    i = int(round(f0 / (FS / len(f))))
    m = (f > 4.0)
    m[max(0, i - 3):i + 4] = False
    ref = np.median(P[m]) if mode == "med" else np.mean(P[m])
    return np.sqrt(P[i]) / np.sqrt(ref)

names = ["N", "IR", "B", "OR"]
for n in range(6):
    fr = rpms[n] / 60.0
    print(f"\n===== window {n}  true={names[int(y[n])]}  rpm={rpms[n]:.0f}  fr={fr:.3f} Hz")
    for (lo, hi) in BANDS:
        f, P = envspec(X[n], lo, hi)
        pts = [("FTF", o["ftf"] * fr), ("BSF", o["bsf"] * fr), ("2BSF", 2 * o["bsf"] * fr),
               ("FTF+BSF", (o["ftf"] + o["bsf"]) * fr), ("FTF-BSF", (o["ftf"] - o["bsf"]) * fr),
               ("1x", 1.0 * fr), ("2x", 2.0 * fr),
               ("BPFO", o["bpfo"] * fr), ("2BPFO", 2 * o["bpfo"] * fr),
               ("BPFI", o["bpfi"] * fr)]
        zm = " ".join(f"{k}={zref(P, f, v, 'med'):4.1f}" for k, v in pts if v > 4.0)
        print(f"  band {lo:5d}-{hi:5d} [median ref]: {zm}")
        zk = " ".join(f"{k}={zref(P, f, v, 'mean'):5.1f}" for k, v in pts if v > 4.0)
        print(f"  band {lo:5d}-{hi:5d} [mean   ref]: {zk}")
