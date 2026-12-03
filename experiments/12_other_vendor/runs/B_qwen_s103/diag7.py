"""Diagnostic v7: band scan - where is the FTF line strongest relative to the
masked noise floor?  (numpy pipeline verified identical to torch in diag6)
Analysis-only."""
import numpy as np
import sys
sys.path.insert(0, ".")
from t2w_base import fault_orders, bandpass, FS, WIN, POOL, FGRID, NPH

o = fault_orders()
data = np.load("cases.npz")
X = data["X"].astype(np.float64)
y = data["y"]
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

def mask_bins(fr):
    excl = set()
    orders = [float(k) for k in range(1, 21) if k * fr < FGRID[-1]]
    orders += [o["bpfi"], 3 * o["bpfi"], o["bpfi"] - 1, o["bpfi"] + 1,
               o["ftf"], o["bsf"], 2 * o["bsf"], o["ftf"] + o["bsf"], 4 * o["bsf"],
               o["bpfo"], 2 * o["bpfo"]]
    for q in orders:
        f0 = q * fr
        if f0 < FGRID[0]:
            continue
        idx = np.where(np.abs(FGRID - f0) <= 0.01 * f0 + 1.0)[0]
        excl.update(int(i) for i in idx)
    m = np.ones(F, bool)
    for i in excl:
        m[i] = False
    return m

BANDS = [(500, 1500), (800, 2000), (1000, 3000), (1200, 2600), (1500, 3500),
         (2000, 4000), (2500, 5000), (3000, 6000), (3500, 5500), (4000, 8000),
         (1000, 4000), (2000, 6000)]
QS = {"FTF": o["ftf"], "BSF": o["bsf"], "2BSF": 2 * o["bsf"], "FTF+BSF": o["ftf"] + o["bsf"],
      "4BSF": 4 * o["bsf"], "BPFO": o["bpfo"], "2BPFO": 2 * o["bpfo"], "BPFI": o["bpfi"],
      "3BPFI": 3 * o["bpfi"], "BPFI-1": o["bpfi"] - 1, "BPFI+1": o["bpfi"] + 1}

rows = []
for n in range(6):
    fr = rpms[n] / 60.0
    mask = mask_bins(fr)
    for (lo, hi) in BANDS:
        m = v1_spectra_npy(X[n], lo, hi)
        ref = m[mask].mean()
        r = {lab: m[int(np.argmin(np.abs(FGRID - q * fr)))] / ref for lab, q in QS.items()}
        fam = r["FTF"] + 0.5 * max(r["BSF"], r["2BSF"])
        rows.append((n, lo, hi, r, fam))

print(f"{'win':>3} {'band':>12} | {'FTF':>5} {'BSF':>5} {'2BSF':>5} {'F+B':>5} | fam   | {'BPFO':>5} {'2BPFO':>5} {'BPFI':>5} {'3BPFI':>5}")
for (n, lo, hi, r, fam) in rows:
    tag = "B" if y[n] == 2 else "N"
    print(f"w{n}{tag:>2} {lo:5d}-{hi:5d} | {r['FTF']:5.2f} {r['BSF']:5.2f} {r['2BSF']:5.2f} {r['FTF+BSF']:5.2f} | {fam:5.2f} | {r['BPFO']:5.2f} {r['2BPFO']:5.2f} {r['BPFI']:5.2f} {r['3BPFI']:5.2f}")
