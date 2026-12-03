"""Diagnostic v8: extend band scan to the v1 band bank, test mask tolerance variants,
and report final-candidate scores for B / IR / OR.  (numpy pipeline == torch, diag6)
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

def mask_bins(fr, tol_fn):
    excl = set()
    orders = [float(k) for k in range(1, 21) if k * fr < FGRID[-1]]
    orders += [o["bpfi"], 3 * o["bpfi"], o["bpfi"] - 1, o["bpfi"] + 1,
               o["ftf"], o["bsf"], 2 * o["bsf"], o["ftf"] + o["bsf"], 4 * o["bsf"],
               o["bpfo"], 2 * o["bpfo"]]
    for q in orders:
        f0 = q * fr
        if f0 < FGRID[0]:
            continue
        idx = np.where(np.abs(FGRID - f0) <= tol_fn(f0))[0]
        excl.update(int(i) for i in idx)
    m = np.ones(F, bool)
    for i in excl:
        m[i] = False
    return m

BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
QS = {"FTF": o["ftf"], "BSF": o["bsf"], "2BSF": 2 * o["bsf"], "FTF+BSF": o["ftf"] + o["bsf"],
      "4BSF": 4 * o["bsf"], "BPFO": o["bpfo"], "2BPFO": 2 * o["bpfo"], "BPFI": o["bpfi"],
      "3BPFI": 3 * o["bpfi"], "BPFI-1": o["bpfi"] - 1, "BPFI+1": o["bpfi"] + 1}

def scores_for(tol_fn):
    out = {}
    for n in range(6):
        fr = rpms[n] / 60.0
        mask = mask_bins(fr, tol_fn)
        Ms = [v1_spectra_npy(X[n], lo, hi) for (lo, hi) in BANDS]
        rec = {}
        for k, m in enumerate(Ms):
            ref = m[mask].mean()
            r = {lab: m[int(np.argmin(np.abs(FGRID - q * fr)))] / ref for lab, q in QS.items()}
            rec[k] = r
        B = {k: rec[k]["FTF"] + 0.5 * max(rec[k]["BSF"], rec[k]["2BSF"]) for k in range(5)}
        IR = {k: (rec[k]["BPFI"] + rec[k]["3BPFI"] + 0.5 * rec[k]["BPFI-1"] + 0.5 * rec[k]["BPFI+1"]) / 3.0
              for k in range(5)}
        OR = {k: 0.5 * (rec[k]["BPFO"] + rec[k]["2BPFO"]) for k in range(5)}
        out[n] = (B, IR, OR)
    return out

for tolname, tol_fn in [("tol=0.01f+1 (v1 rule)", lambda f0: 0.01 * f0 + 1.0),
                        ("tol=2.5 fixed", lambda f0: 2.5)]:
    print(f"\n############ mask {tolname} ############")
    S = scores_for(tol_fn)
    print("B family score by band (1-3k, 3-6k, 6-10k, 10-16k, 16-22k):")
    for n in range(6):
        tag = "B" if y[n] == 2 else "N"
        B, IR, OR = S[n]
        print(f"  w{n}{tag} B:  " + " ".join(f"{B[k]:5.2f}" for k in range(5)) +
              f"   IR max={max(IR.values()):5.2f}  OR max={max(OR.values()):5.2f}")
    # candidate final scores: B in 3-6k only vs B max over {3-6k, 6-10k}; IR/OR max over 5 bands
    for label, bsel in [("B@3-6k", lambda B: B[1]), ("B@max(3-6k,6-10k)", lambda B: max(B[1], B[2]))]:
        print(f"  final {label} scores: ", end="")
        for n in range(6):
            B, IR, OR = S[n]
            s = bsel(B)
            tag = "B" if y[n] == 2 else "N"
            ok = (s > 3.0) == (y[n] == 2)
            print(f"w{n}{tag}:{s:5.2f}{'OK' if ok else '**'}", end="  ")
        print()
