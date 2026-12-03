"""Analysis 2: robust (median/MAD) z-scores of the envelope spectrum at fault frequencies,
raw amplitudes, and what the 100/131 Hz peaks in the ball window are."""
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

    print("=== robust z = (A - med) / (1.4826*MAD), med/MAD per band over FGRID modules ===")
    hdr = "".join(f"{n:>9}" for n in SNAMES)
    print(" " * 11 + hdr)
    RZ = np.zeros((X.shape[0], len(SNAMES)))
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        sf = slot_frs(fr)
        row = []
        for n in SNAMES:
            f = sf[n]
            if f > 1300:
                row.append(f"{'o.r.':>9}")
                RZ[i, SNAMES.index(n)] = np.nan
                continue
            best = -99
            for k in range(len(BANDS)):
                m = M[i, k]
                med = np.median(m)
                mad = np.median(np.abs(m - med))
                if mad < 1e-12:
                    continue
                A = module(E[i, k], f)
                rz = (A - med) / (1.4826 * mad)
                best = max(best, rz)
            RZ[i, SNAMES.index(n)] = best
            row.append(f"{best:9.2f}")
        print(f"w{i} y={int(y[i])} ".ljust(10) + "".join(row))

    print("\n=== max robust z anywhere in FGRID (per window), and its frequency, per band ===")
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        out = []
        for k in range(len(BANDS)):
            m = M[i, k]
            med = np.median(m); mad = np.median(np.abs(m - med))
            rz = (m - med) / (1.4826 * mad)
            j = int(np.argmax(rz))
            out.append(f"b{k}:{rz[j]:5.1f}@{FGRID[j]:.0f}Hz")
        print(f"w{i} y={int(y[i])} rpm={r:.0f}  " + "  ".join(out))

    print("\n=== distribution of robust z per window (all bands x FGRID) ===")
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        vals = []
        for k in range(len(BANDS)):
            m = M[i, k]
            med = np.median(m); mad = np.median(np.abs(m - med))
            vals.append((m - med) / (1.4826 * mad))
        v = np.concatenate(vals)
        print(f"w{i} y={int(y[i])}  p50={np.percentile(v,50):5.2f} p90={np.percentile(v,90):5.2f} "
              f"p99={np.percentile(v,99):5.2f} p99.9={np.percentile(v,99.9):5.2f} max={v.max():5.2f}")

    print("\n=== raw module (best band) at 100 Hz / 131 Hz / FTF / 0.5x shaft, per band ===")
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        line = f"w{i} y={int(y[i])} rpm={r:.0f}  "
        for n, f in [("100Hz", 100.0), ("131Hz", 131.0), ("FTF", o["ftf"] * fr), ("0.5x", 0.5 * fr),
                     ("BSF", o["bsf"] * fr), ("2BSF", o["bsf"] * 2 * fr),
                     ("BSF-1x", o["bsf"] * fr - fr), ("BSF+1x", o["bsf"] * fr + fr)]:
            mods = [module(E[i, k], f) for k in range(len(BANDS))]
            kb = int(np.argmax(mods))
            line += f"{n}={mods[kb]:7.4f}(b{kb}) "
        print(line)

    print("\n=== raw module at IR/OR slot frequencies, best band ===")
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        line = f"w{i} y={int(y[i])} rpm={r:.0f}  "
        for n in ["BPFO", "2BPFO", "BPFO-1x", "BPFO+1x", "BPFI", "3BPFI", "BPFI-1x", "BPFI+1x"]:
            f = slot_frs(fr)[n]
            mods = [module(E[i, k], f) for k in range(len(BANDS))]
            kb = int(np.argmax(mods))
            line += f"{n}={mods[kb]:7.4f}(b{kb}) "
        print(line)

    # fine peak search in w0 vs w1 in band0 & band1 (raw module), 140-500 Hz step 0.5
    print("\n=== fine raw-module scan 140-500 Hz step 0.5 (band0 = 1000-3000) top 12 ===")
    ff = np.arange(140.0, 500.5, 0.5)
    for i in [0, 1, 4]:
        r = float(rpm[i]); fr = r / 60.0
        for k in [0, 1]:
            A = np.array([module(E[i, k], f) for f in ff])
            top = np.argsort(A)[::-1][:12]
            desc = ", ".join(f"{ff[j]:6.1f}:{A[j]:7.4f}" for j in top)
            print(f"w{i} y={int(y[i])} b{k}  {desc}")

main()
