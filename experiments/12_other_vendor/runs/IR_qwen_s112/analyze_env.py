"""Independent envelope-spectrum analysis of the 6 windows (separate analysis script).
Re-implements the v1 chain (bandpass -> |.| -> decimate -> Hann-windowed DFT -> z-score)
to confirm where the fault energy sits, and to check candidate IR templates.
"""
import numpy as np
from t2w_base import fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
o = fault_orders()

def envelope_spectra(x, K_bands=BANDS):
    """Return dict band -> z-scores on FGRID, as in the v1 net (exact amplitude version)."""
    L = (WIN - TAPS + 1) // POOL
    tt = np.arange(L) / FENV
    hann = np.hanning(L)
    out = {}
    for lo, hi in K_bands:
        h = bandpass(lo, hi)[::-1]                    # torch conv = correlation
        b = np.convolve(x, h, mode="valid")[:L * POOL]
        env = np.abs(b).reshape(L, POOL).mean(axis=1)  # rectify then decimate (AvgPool)
        env = env - env.mean()
        c = hann * np.cos(2 * np.pi * np.outer(FGRID, tt))   # (F, L)
        s = hann * np.sin(2 * np.pi * np.outer(FGRID, tt))   # (F, L)
        amp = 2 * np.sqrt((c @ env) ** 2 + (s @ env) ** 2) / hann.sum()
        m = amp.mean() + 1e-12
        sd = amp.std() + 1e-12
        out[(lo, hi)] = (amp - m) / sd
    return out

freqs = {"BPFO": o["bpfo"], "2BPFO": 2 * o["bpfo"], "BPFI": o["bpfi"], "2BPFI": 2 * o["bpfi"],
         "BSF": o["bsf"], "2BSF": 2 * o["bsf"], "4BSF": 4 * o["bsf"], "FTF": o["ftf"],
         "1x": 1.0, "2x": 2.0, "3x": 3.0}

for i in range(len(y)):
    fr = rpm[i] / 60.0
    zs = envelope_spectra(X[i])
    print(f"--- win {i}  y={y[i]}  rpm={rpm[i]:.0f}  (fr={fr:.3f} Hz)")
    for name, ord_ in freqs.items():
        f0 = ord_ * fr
        if f0 > 600 or f0 < 5:
            continue
        row = []
        for bk, Z in zs.items():
            idx = np.where(np.abs(FGRID - f0) <= 1.0)[0]   # slot width ~ v1 tolerance at these freqs
            row.append(f"{bk[0]//1000}-{bk[1]//1000}k:{Z[idx].max():+.1f}")
        print(f"  {name:5s} {f0:7.2f} Hz | " + " | ".join(row))

# raw FFT peaks of win 0 vs win 1 for context
for i in (0, 1):
    x = X[i]
    H = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / FS)
    top = np.argsort(H)[::-1][:8]
    print(f"win {i} top raw-spectrum lines (Hz, rel amp):",
          [(round(f[k], 1), round(H[k] / H.max(), 2)) for k in sorted(top, key=lambda k: f[k])])
