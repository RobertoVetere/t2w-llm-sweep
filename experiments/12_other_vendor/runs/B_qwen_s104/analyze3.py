"""Analysis 3: global (cross-band) robust z at slot frequencies; per-class template sums;
precise peak locations in the ball window; order-fitting of the ball-window lines."""
import numpy as np, torch
import t2w_base as base

FS, WIN, TAPS, POOL, FENV = base.FS, base.WIN, base.TAPS, base.POOL, base.FS / base.POOL
BANDS = base.BANDS
L = (WIN - TAPS + 1) // POOL
FGRID = base.FGRID
o = base.fault_orders()

def bandpass(lo, hi, n=TAPS):
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())

def envelope(X):
    e = np.zeros((X.shape[0], len(BANDS), L))
    for k, (lo, hi) in enumerate(BANDS):
        h = bandpass(lo, hi)[::-1]
        for i in range(X.shape[0]):
            y = np.convolve(X[i], h, mode="valid")
            e[i, k] = np.abs(y)[:POOL * L].reshape(L, POOL).mean(axis=1)
    return e

def module(e_k, f):
    t = np.arange(L) / FENV
    w = np.hanning(L)
    c = np.sum(w * e_k * np.cos(2 * np.pi * f * t)) / np.sum(w)
    s = np.sum(w * e_k * np.sin(2 * np.pi * f * t)) / np.sum(w)
    return np.hypot(c, s)

def slot_frs(fr):
    return {
        "BSF-1x": o["bsf"] * fr - fr, "BSF": o["bsf"] * fr, "BSF+1x": o["bsf"] * fr + fr,
        "2BSF-1x": o["bsf"] * 2 * fr - fr, "2BSF": o["bsf"] * 2 * fr, "2BSF+1x": o["bsf"] * 2 * fr + fr,
        "3BSF": o["bsf"] * 3 * fr,
        "BPFO": o["bpfo"] * fr, "2BPFO": o["bpfo"] * 2 * fr,
        "BPFO-1x": o["bpfo"] * fr - fr, "BPFO+1x": o["bpfo"] * fr + fr,
        "BPFI": o["bpfi"] * fr, "3BPFI": o["bpfi"] * 3 * fr,
        "BPFI-1x": o["bpfi"] * fr - fr, "BPFI+1x": o["bpfi"] * fr + fr,
        "FTF": o["ftf"] * fr,
    }
SNAMES = list(slot_frs(1.0).keys())

def main():
    d = np.load("cases.npz")
    X, y, rpm = d["X"], d["y"], d["rpm"]
    E = envelope(X)
    M = np.zeros((X.shape[0], len(BANDS), len(FGRID)))
    for i in range(X.shape[0]):
        for k in range(len(BANDS)):
            M[i, k] = np.array([module(E[i, k], f) for f in FGRID])

    # ---- global robust z stats per window ----
    gmed, gmad = [], []
    for i in range(X.shape[0]):
        v = M[i].ravel()
        med = np.median(v)
        mad = np.median(np.abs(v - med))
        gmed.append(med); gmad.append(1.4826 * mad)
        print(f"w{i} y={int(y[i])}  global med={med:.6f}  scale={gmad[-1]:.6f}")

    def zglob(i, k, f):
        return (module(E[i, k], f) - gmed[i]) / gmad[i]

    print("\n=== GLOBAL robust z at slot frequencies (best band), all windows ===")
    hdr = "".join(f"{n:>9}" for n in SNAMES)
    print(" " * 11 + hdr)
    G = np.zeros((X.shape[0], len(SNAMES)))
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        sf = slot_frs(fr)
        row = []
        for n in SNAMES:
            f = sf[n]
            if f > 620:
                row.append(f"{'o.r.':>9}")
                G[i, SNAMES.index(n)] = np.nan
                continue
            best = max(zglob(i, k, f) for k in range(len(BANDS)))
            G[i, SNAMES.index(n)] = best
            row.append(f"{best:9.2f}")
        print(f"w{i} y={int(y[i])} ".ljust(10) + "".join(row))

    # ---- class template sums (equal weights, max over bands done inside) ----
    print("\n=== class template sums (equal weights per harmonic group) under global robust z ===")
    tmpl = {
        "B":  ["BSF", "BSF-1x", "BSF+1x", "2BSF", "2BSF-1x", "2BSF+1x", "3BSF"],
        "OR": ["BPFO", "2BPFO", "BPFO-1x", "BPFO+1x"],
        "IR": ["BPFI", "3BPFI", "BPFI-1x", "BPFI+1x"],
    }
    for c, slots in tmpl.items():
        line = f"{c}: "
        for i in range(X.shape[0]):
            vals = [G[i, SNAMES.index(s)] for s in slots]
            vals = [v for v in vals if not np.isnan(v)]
            line += f"w{i}={np.mean(vals):7.2f} "
        print(line)

    # ---- precise peak locations, w0 and w1, bands 0 and 1, 5-300 Hz, 0.25 step ----
    print("\n=== precise local maxima (0.25 Hz) in band0 & band1, 5-300 Hz ===")
    ff = np.arange(5.0, 300.25, 0.25)
    for i in [0, 1]:
        r = float(rpm[i]); fr = r / 60.0
        for k in [0, 1]:
            A = np.array([module(E[i, k], f) for f in ff])
            floor = np.median(A) * 3
            peaks = []
            for j in range(1, len(A) - 1):
                if A[j] > floor and A[j] >= A[j - 1] and A[j] >= A[j + 1] and A[j] > A[j-2] and A[j] > A[j+2]:
                    peaks.append((ff[j], A[j]))
            peaks.sort(key=lambda t: -t[1])
            desc = ", ".join(f"{p[0]:7.2f}:{p[1]:8.5f}" for p in peaks[:14])
            print(f"w{i} y={int(y[i])} b{k}  {desc}")

    # ---- order fitting of w0's main lines (fr in [27.5, 30.5]) ----
    print("\n=== order fit: which (orders, shaft) reproduces w0 lines 100.5, 131.5, 157.5, 164.5, 188.3, 208.7 ? ===")
    targets = [100.5, 131.5, 157.5, 164.5, 188.3, 208.7]
    bases = {"shaft": 1.0, "BPFO": o["bpfo"], "BSF": o["bsf"], "BPFI": o["bpfi"], "FTF": o["ftf"]}
    # search: f = fr * (a + b*BPFO + c*BSF + d*BPFI + e*FTF), small ints
    best = {}
    for t in targets:
        cands = []
        for frp in np.arange(27.5, 30.51, 0.05):
            for a in range(-4, 5):
                for b in range(-2, 3):
                    for c in range(-2, 3):
                        for d in range(-2, 3):
                            for e in range(-2, 3):
                                ordr = a + b * o["bpfo"] + c * o["bsf"] + d * o["bpfi"] + e * o["ftf"]
                                if abs(ordr) < 0.5:
                                    continue
                                f = frp * ordr
                                if abs(f - t) < 0.6:
                                    cands.append((abs(f - t), round(frp, 2), a, b, c, d, e, round(f, 2)))
        cands.sort()
        best[t] = cands[:4]
        print(f"line {t:7.2f} Hz: " + " | ".join(f"fr={c[1]} a{c[2]} b{c[3]} c{c[4]} d{c[5]} e{c[6]} -> {c[7]}" for c in cands[:4]) if cands else f"line {t}: none")

main()
