"""Diagnostic v3: replicate v1's pipeline in numpy, then evaluate candidate
global-reference z-normalizations and candidate ball-fault templates.

Writes full output to diag3_out.txt (this script is analysis-only).
"""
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

BANDS = [(1000, 3000), (3000, 6000), (6000, 10000)]  # as in v1

# precompute v1-style band envelope spectra m[k, i]  (Hann-windowed, DC-free, max of NPH cosines)
def v1_spectra(x):
    M = []
    for (lo, hi) in BANDS:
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
        M.append(m)
    return np.array(M)  # (K, F)

def layernorm(m):
    mu = m.mean(); sd = m.std() + 1e-5
    return (m - mu) / sd

def bins_near(fr, orders, grid, tol_fn):
    out = set()
    for q in orders:
        f0 = q * fr
        if f0 < grid[0]:
            continue
        tol = tol_fn(f0)
        idx = np.where(np.abs(grid - f0) <= tol)[0]
        out.update(int(i) for i in idx)
    return out

out = []
def p(*a):
    out.append(" ".join(str(x) for x in a))

p("orders:", {k: round(v, 3) for k, v in o.items()})
p("L =", L, " F =", F, " FGRID[0],FGRID[-1] =", FGRID[0], FGRID[-1])

SPECS = [v1_spectra(X[n]) for n in range(6)]
names = ["N", "IR", "B", "OR"]

# ---- 1) replicate v1 per-band LayerNorm z and compare with report_v1.md ----
p("\n--- v1 replication: per-band LayerNorm z at fault orders ---")
for n in range(6):
    fr = rpms[n] / 60.0
    p(f"w{n} true={names[int(y[n])]} rpm={rpms[n]:.0f}")
    for k, (lo, hi) in enumerate(BANDS):
        z = layernorm(SPECS[n][k])
        vals = {}
        for lab, q in [("BPFO", o["bpfo"]), ("2BPFO", 2 * o["bpfo"]), ("BPFI", o["bpfi"]),
                       ("BSF", o["bsf"]), ("2BSF", 2 * o["bsf"]), ("FTF", o["ftf"]),
                       ("1x", 1.0), ("2x", 2.0)]:
            i = int(np.argmin(np.abs(FGRID - q * fr)))
            vals[lab] = round(float(z[i]), 2)
        p("   ", (lo, hi), "maxz=", round(float(z.max()), 2), vals)

# ---- 2) candidate global-reference z on the same spectra ----
TOL = lambda f0: 0.01 * f0 + 1.0   # same tolerance rule as v1 bin selection

def template_orders(fr):
    # all bins that are "interesting" and must be EXCLUDED from the noise reference:
    # shaft-order tones + every template bin of all three fault classes
    q = []
    for k in range(1, 21):            # shaft orders 1x..20x (envelope tones of the machine)
        if k * fr < FGRID[-1]:
            q.append(float(k))
    q += [o["bpfi"], 3 * o["bpfi"], o["bpfi"] - 1, o["bpfi"] + 1,          # IR template
          o["ftf"], o["ftf"] + o["bsf"], abs(o["ftf"] - o["bsf"]), 2 * o["bsf"],  # B template
          o["bpfo"], 2 * o["bpfo"]]                                            # OR template
    return q

p("\n--- candidate global z: (m - mean(M_k))/ (sqrt2 * mean(M_k)), M_k = bins not in template/shaft set ---")
for n in range(6):
    fr = rpms[n] / 60.0
    p(f"w{n} true={names[int(y[n])]} rpm={rpms[n]:.0f}")
    for k, (lo, hi) in enumerate(BANDS):
        m = SPECS[n][k]
        excl = bins_near(fr, template_orders(fr), FGRID, TOL)
        mask = np.ones(F, bool)
        for i in excl:
            mask[i] = False
        ref = m[mask].mean()
        z = (m - ref) / (np.sqrt(2) * ref)
        vals = {}
        for lab, q in [("BPFO", o["bpfo"]), ("2BPFO", 2 * o["bpfo"]), ("BPFI", o["bpfi"]),
                       ("BSF", o["bsf"]), ("2BSF", 2 * o["bsf"]), ("FTF", o["ftf"]),
                       ("FTF+BSF", o["ftf"] + o["bsf"]), ("FTF-BSF", abs(o["ftf"] - o["bsf"]))]:
            i = int(np.argmin(np.abs(FGRID - q * fr)))
            vals[lab] = round(float(z[i]), 2)
        p("   ", (lo, hi), "n_excl=", len(excl), vals)
        # top bins of the raw spectrum for context
        idx = np.argsort(m)[::-1][:10]
        p("        top bins:", " ".join(f"{FGRID[i]:.0f}Hz:{m[i]:.3f}" for i in idx))

with open("diag3_out.txt", "w") as fh:
    fh.write("\n".join(out) + "\n")
print("\n".join(out))
