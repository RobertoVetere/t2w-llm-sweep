"""Iteration-2 analysis (separate script; not part of any delivered network).

Questions answered here, all by direct measurement on the 6 case windows and
on synthetic signals:
  1) FTF / 1x-shaft sidebands of the BPFI lines in the IR window vs healthy
     windows (the textbook *secondary* inner-race signature);
  2) 3rd BPFI harmonic in every window (candidate extra template line?);
  3) 3rd BPFO harmonic in every window (does it leak into the 2xBPFI window
     of the IR detector? how big, in z-units?);
  4) what are the healthy windows' strongest envelope lines (machine orders,
     to confirm none sits at a bearing-fault order);
  5) synthetic OR fault: how much does the 3xBPFO line raise the IR score
     (cross-class crosstalk), and does the OR detector still dominate?
  6) synthetic small-spall IR fault: does the 1st BPFI line alone clear TAU
     while the 2nd is still at the floor (justification of the max rule)?
"""
import numpy as np
import torch
import torch.nn.functional as F
import t2w_base as T
import iter1

rng = np.random.default_rng(7)
FS, WIN = T.FS, T.WIN
o = T.fault_orders()
CLS = ["Normal", "IR", "B", "OR"]
K = len(T.BANDS)


def zs_of(net, x):
    yy = torch.relu(net.fb(x))
    e = net.pool(net.absum(yy))
    z = torch.relu(net.fourier(e))
    B, Kc, _ = z.shape
    m = z.view(B * Kc, 1, -1)
    m = F.max_pool1d(m, T.NPH, T.NPH).view(B, Kc, net.F)
    return net.norm(m)


def zrow(zs, r, order):
    """per-band z at the grid bin nearest to `order * fr`."""
    fr = r / 60.0
    f0 = order * fr
    if not (T.FGRID[0] <= f0 <= T.FGRID[-1]):
        return None
    j = int(np.argmin(np.abs(T.FGRID - f0)))
    return [zs[0, k, j].item() for k in range(K)]


def show(tag, zs, r, orders):
    s = f"  {tag:22s}"
    for name, ord_ in orders:
        row = zrow(zs, r, ord_)
        if row is None:
            s += f" | {name:>10s}    --"
        else:
            s += " | " + " ".join(f"{name}={v:4.1f}" for v in [row[max(range(len(row)), key=lambda k: row[k])]] and [] )
            s = s[: -len(f" | {name}={row[0]:4.1f}")]
            s += " | " + " ".join(f"{v:4.1f}" for v in row)
    print(s)


print("=== 1-3: sidebands, 3x harmonics, 3xBPFO leakage (network band-z space) ===")
d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
ORDS = [
    ("1BPFI", o['bpfi']), ("BPFI-FTF", o['bpfi'] - T.fault_orders()['ftf']),
    ("BPFI+FTF", o['bpfi'] + T.fault_orders()['ftf']),
    ("2BPFI", 2 * o['bpfi']), ("3BPFI", 3 * o['bpfi']),
    ("1BPFO", o['bpfo']), ("2BPFO", 2 * o['bpfo']), ("3BPFO", 3 * o['bpfo']),
    ("1BSF", o['bsf']), ("2BSF", 2 * o['bsf']), ("4BSF", 4 * o['bsf']),
    ("1x", 1.0), ("2x", 2.0),
]
for i in range(len(X)):
    r = float(rpm[i])
    net = T.HandNet(r)
    x = torch.tensor(X[i], dtype=torch.float32).view(1, 1, WIN)
    zs = zs_of(net, x)
    print(f"[{i}] true={int(y[i])} rpm={r:.0f}   bands 1-3k / 3-6k / 6-10k / 10-16k / 16-22k (z)")
    for name, ord_ in ORDS:
        row = zrow(zs, r, ord_)
        if row is None:
            print(f"   {name:10s} off-grid")
        else:
            print(f"   {name:10s} " + "  ".join(f"{v:6.2f}" for v in row))

print("\n=== 4: healthy windows -- top-8 lines of the full-band Hilbert envelope ===")
def env_spec(x):
    n = len(x)
    Xf = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    h[1:n // 2] = 1
    h[n // 2] = 1
    e = np.abs(np.fft.ifft(Xf * h)) - np.mean(np.abs(np.fft.ifft(Xf * h)))
    S = np.abs(np.fft.rfft(e))
    f = np.fft.rfftfreq(n, 1.0 / FS)
    return f, S

for i in range(len(X)):
    r = float(rpm[i])
    fr = r / 60.0
    f, S = env_spec(X[i])
    m = (f >= 5) & (f <= 600)
    fm, Sm = f[m], S[m]
    z = (Sm - Sm.mean()) / (Sm.std() + 1e-12)
    top = np.argsort(z)[::-1][:8]
    print(f"[{i}] true={int(y[i])} rpm={r:.0f}")
    for t in top:
        print(f"    {fm[t]:8.1f} Hz  z={z[t]:6.2f}  order={fm[t]/fr:7.3f}")

print("\n=== 5/6: synthetic checks with iter1.Net ===")
def burst_train(f_rate, res=4200.0, depth=1.0, seed=0):
    rr = np.random.default_rng(seed)
    t = np.arange(WIN) / FS
    x = 0.3 * np.sin(2 * np.pi * 1.0 * (1730 / 60.0) * t) + 0.2 * np.sin(2 * np.pi * 2.0 * (1730 / 60.0) * t)
    f0 = f_rate * (1730 / 60.0)
    step = max(1, int(round(FS / f0)))
    LB = 96
    tt = np.arange(LB) / FS
    b = depth * np.exp(-tt / 0.002) * np.sin(2 * np.pi * res * tt)
    for i0 in range(0, WIN - LB, step):
        x[i0:i0 + LB] += b
    return x + 0.05 * rr.standard_normal(WIN)

net = iter1.Net(1730.0)
tests = [
    ("healthy 1x+2x only", np.zeros(WIN)),
    ("OR burst @1*BPFO (depth 1.0)", burst_train(1 * o['bpfo'], depth=1.0)),
    ("OR burst @1*BPFO (depth 0.5)", burst_train(1 * o['bpfo'], depth=0.5)),
    ("IR burst @1*BPFI (depth 0.2, small spall)", burst_train(1 * o['bpfi'], depth=0.2)),
    ("IR burst @1*BPFI (depth 0.5)", burst_train(1 * o['bpfi'], depth=0.5)),
    ("IR burst @1*BPFI (depth 1.0)", burst_train(1 * o['bpfi'], depth=1.0)),
    ("B  burst @2*BSF (depth 1.0)", burst_train(2 * o['bsf'], depth=1.0)),
    ("B  burst @1*BSF (depth 1.0)", burst_train(1 * o['bsf'], depth=1.0)),
]
print("   (all at 1730 rpm; TAU = 3.0)")
for name, x in tests:
    out = net(torch.tensor(x, dtype=torch.float32).view(1, 1, WIN))[0]
    pred = CLS[int(out.argmax())]
    fa = [CLS[j] for j in range(4) if out[j].item() > T.TAU]
    print(f"{name:38s} N/IR/B/OR = "
          + " ".join(f"{v:6.2f}" for v in out.tolist())
          + f"  -> {pred:6s}  lines>TAU: {fa}")

print("\n=== 5b: OR burst, per-band z at the 2xBPFI line (crosstalk path) ===")
r = 1730.0
netv = T.HandNet(r)
for depth in (1.0,):
    x = burst_train(1 * o['bpfo'], depth=depth)
    zs = zs_of(netv, torch.tensor(x, dtype=torch.float32).view(1, 1, WIN))
    fr = r / 60.0
    for name, ord_ in [("1BPFO", o['bpfo']), ("2BPFO", 2 * o['bpfo']),
                       ("3BPFO", 3 * o['bpfo']), ("2BPFI", 2 * o['bpfi'])]:
        row = zrow(zs, r, ord_)
        print(f"  depth={depth} {name:6s} " + "  ".join(f"{v:6.2f}" for v in row))

print("\n=== 6b: small IR spall (depth 0.2), per-band z at BPFI lines ===")
for depth in (0.2, 0.5, 1.0):
    x = burst_train(1 * o['bpfi'], depth=depth)
    zs = zs_of(netv, torch.tensor(x, dtype=torch.float32).view(1, 1, WIN))
    rows = [(n, zrow(zs, r, ord_)) for n, ord_ in [("1BPFI", o['bpfi']), ("2BPFI", 2 * o['bpfi'])]]
    line = f"  depth={depth}"
    for n, row in rows:
        line += f"   {n}: " + " ".join(f"{v:4.1f}" for v in row)
    print(line)
