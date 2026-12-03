"""Exact crash thresholds of iter1/v1 + low-rpm behaviour of iter2."""
import numpy as np
import torch
import t2w_base as T
import iter1
import iter2

def first_crash(mod, cls, lo, hi):
    for r in np.arange(lo, hi, 5.0):
        try:
            cls(r)
        except Exception:
            return r
    return None

print("first crashing rpm (5 rpm steps):")
print("  iter1 (limit = 2*BPFI off-grid):", first_crash(iter1, iter1.Net, 3300, 4200))
print("  v1    (limit = 4*BSF  off-grid):", first_crash(T, T.HandNet, 3600, 4200))

print("\nlow-rpm end with iter2:")
o = T.fault_orders()
FS, WIN = T.FS, T.WIN

def burst_train(f_rate, res=4200.0, depth=1.0, fr=None, seed=0):
    rr = np.random.default_rng(seed)
    t = np.arange(WIN) / FS
    x = 0.3 * np.sin(2 * np.pi * fr * t) + 0.2 * np.sin(2 * np.pi * 2 * fr * t)
    f0 = f_rate * fr
    step = max(1, int(round(FS / f0)))
    LB = 96
    tt = np.arange(LB) / FS
    b = depth * np.exp(-tt / 0.002) * np.sin(2 * np.pi * res * tt)
    for i0 in range(0, WIN - LB, step):
        x[i0:i0 + LB] += b
    return x + 0.05 * rr.standard_normal(WIN)

CLS = ["Normal", "IR", "B", "OR"]
for rr in (300.0, 150.0, 120.0, 60.0, 25.0):
    fr = rr / 60.0
    net = iter2.Net(rr)
    silent = net(torch.zeros(1, 1, WIN))[0].tolist()
    print(f"rpm={rr:6.0f} nh={net.nh} (ir/b/or = {net.nh_ir}/{net.nh_b}/{net.nh_or}) "
          f"silent: " + " ".join(f"{v:6.2f}" for v in silent))
    for name, f in [("IR @1BPFI", o['bpfi']), ("OR @1BPFO", o['bpfo']),
                    ("B  @2BSF", 2 * o['bsf']), ("B  @1BSF", o['bsf'])]:
        if not (T.FGRID[0] - 1 <= f * fr <= T.FGRID[-1] + 1):
            continue
        x = burst_train(f, fr=fr)
        out = net(torch.tensor(x, dtype=torch.float32).view(1, 1, WIN))[0]
        print(f"    {name:12s} -> " + " ".join(f"{v:6.2f}" for v in out.tolist())
              + f"  -> {CLS[int(out.argmax())]}")
