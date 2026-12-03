"""Analysis of the 6 cases: replicate v1 pipeline by hand, inspect envelope-spectrum z-scores
at the exact bearing-fault frequencies (and neighbourhoods) for every window."""
import numpy as np, torch, math
import t2w_base as base

FS, WIN, TAPS, POOL, FENV = base.FS, base.WIN, base.TAPS, base.POOL, base.FS / base.POOL
BANDS = base.BANDS
L = (WIN - TAPS + 1) // POOL
FGRID = base.FGRID
o = base.fault_orders()
print("orders:", o, " L =", L)

def bandpass(lo, hi, n=TAPS):
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())

def envelope(X):
    # same as HandNet: conv (correlation) with h[::-1] -> relu -> pair sum -> avgpool (non-overlap)
    e = np.zeros((X.shape[0], len(BANDS), L))
    for k, (lo, hi) in enumerate(BANDS):
        h = bandpass(lo, hi)[::-1]
        for i in range(X.shape[0]):
            y = np.convolve(X[i], h, mode="valid")
            a = np.abs(y)[:POOL * L].reshape(L, POOL).mean(axis=1)   # AvgPool1d(POOL, POOL)
            e[i, k] = a
    return e

def module(e_k, f):
    # Hann-windowed complex amplitude at exact freq f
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
        "FTF": o["ftf"] * fr, "shaft": fr, "2shaft": 2 * fr, "3shaft": 3 * fr, "4shaft": 4 * fr,
    }
SNAMES = list(slot_frs(1.0).keys())

def main():
    d = np.load("cases.npz")
    X, y, rpm = d["X"], d["y"], d["rpm"]
    E = envelope(X)

    Z = np.zeros((X.shape[0], len(BANDS), len(FGRID)))
    M = np.zeros((X.shape[0], len(BANDS), len(FGRID)))
    for i in range(X.shape[0]):
        for k in range(len(BANDS)):
            m = np.array([module(E[i, k], f) for f in FGRID])
            M[i, k] = m
            Z[i, k, :] = (m - m.mean()) / m.std()

    def zexact(i, k, f):
        m = M[i, k]
        return (module(E[i, k], f) - m.mean()) / m.std()

    print("\n=== sanity: hand pipeline vs actual HandNet ===")
    with torch.no_grad():
        for i in range(X.shape[0]):
            net = base.HandNet(float(rpm[i]))
            out, sc = net(torch.tensor(X[i:i + 1], dtype=torch.float32)[:, None, :], return_scores=True)
            print(f"w{i}: logits N/IR/B/OR = {[round(v, 2) for v in out[0].tolist()]}  scores = {[round(v, 2) for v in sc[0].tolist()]}")

    print("\n=== v1-style scores with EXACT frequency slots (max over bands) ===")
    hdr = "".join(f"{n:>10}" for n in SNAMES)
    print(" " * 12 + hdr)
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        sf = slot_frs(fr)
        row = []
        for n in SNAMES:
            zs = [zexact(i, k, sf[n]) for k in range(len(BANDS))]
            row.append(f"{max(zs):10.2f}")
        print(f"w{i} y={int(y[i])} ".ljust(11) + "".join(row))

    print("\n=== raw envelope module (no z) at slot frequencies, best band in (b#) ===")
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        sf = slot_frs(fr)
        line = f"w{i} y={int(y[i])} rpm={r:.0f}  "
        for n in ["BSF-1x", "BSF", "BSF+1x", "2BSF-1x", "2BSF", "2BSF+1x", "3BSF"]:
            f = sf[n]
            mods = [module(E[i, k], f) for k in range(len(BANDS))]
            kb = int(np.argmax(mods))
            line += f"{n}={mods[kb]:7.3f}(b{kb}) "
        print(line)

    print("\n=== fine scan of z (max over bands, per-band grid mean/std), 10-600Hz step 1: top 18 per window ===")
    ff = np.arange(10.0, 600.5, 1.0)
    ZZ = {}
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        rows = []
        for k in range(len(BANDS)):
            m = M[i, k]
            a = np.array([module(E[i, k], f) for f in ff])
            rows.append((a - m.mean()) / m.std())
        A = np.max(rows, axis=0)
        ZZ[i] = (ff, A)
        top = np.argsort(A)[::-1][:18]
        desc = ", ".join(f"{ff[j]:6.1f}:{A[j]:6.2f}" for j in top)
        print(f"w{i} y={int(y[i])} rpm={r:.0f}  {desc}")

    # where are the machine tones relative to shaft harmonics, per window?
    print("\n=== z at integer shaft orders 1..20 (max over bands) ===")
    hdr = "".join(f"{j:>6}x" for j in range(1, 21))
    print(" " * 12 + hdr)
    for i in range(X.shape[0]):
        r = float(rpm[i]); fr = r / 60.0
        row = []
        for j in range(1, 21):
            f = j * fr
            if f > 600:
                row.append(f"{'--':>6}")
                continue
            zs = [zexact(i, k, f) for k in range(len(BANDS))]
            row.append(f"{max(zs):6.2f}")
        print(f"w{i} y={int(y[i])} ".ljust(11) + "".join(row))

main()
