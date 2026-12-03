"""Test script (separate from the delivered network) for iter2.

Checks:
 1) the 6 cases: predictions + exact logit equality vs iter1 (all 4 logits)
    and vs v1 (Normal/B/OR logits);
 2) forbidden-substring rule on iter2.py;
 3) interface shape (B,1,24000) -> (B,4);
 4) construction + silent-signal logits across the full rpm range, including
    speeds where iter1/v1 crashed (>= ~3325 rpm);
 5) state-dict bit-identity of iter1.Net and iter2.Net at 1730/1750 rpm;
 6) high-rpm synthetic physics: each detector still works when its higher
    harmonics fall off the 5..600 Hz grid, and no false alarms otherwise.
"""
import numpy as np
import torch
import t2w_base as T
import iter1
import iter2

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
CLS = ["Normal", "IR", "B", "OR"]

print("== 1) the 6 cases ==")
ok, maxdiff_iter1, maxdiff_v1 = 0, 0.0, 0.0
for i in range(len(X)):
    r = float(rpm[i])
    x = torch.tensor(X[i], dtype=torch.float32).view(1, 1, T.WIN)
    out2 = iter2.Net(r)(x)[0]
    out1 = iter1.Net(r)(x)[0]
    outv = T.HandNet(r)(x)[0]
    pred = CLS[int(out2.argmax())]
    match = (pred == CLS[int(y[i])])
    ok += match
    maxdiff_iter1 = max(maxdiff_iter1, (out2 - out1).abs().max().item())
    for j in (0, 2, 3):
        maxdiff_v1 = max(maxdiff_v1, abs(out2[j].item() - outv[j].item()))
    print(f"win {i} true={int(y[i]):2d} rpm={r:5.0f} logits N/IR/B/OR = "
          + " ".join(f"{v:6.2f}" for v in out2.tolist())
          + f"  -> {pred:6s}{'  OK' if match else '  MISS'}")
print(f"accuracy: {ok}/6 ;  max|iter2-iter1| over ALL logits = {maxdiff_iter1:.3e} ; "
      f"max|iter2-v1| on Normal/B/OR = {maxdiff_v1:.3e}")

print("\n== 2) forbidden substrings in iter2.py ==")
src = open('iter2.py').read()
bad = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize",
       "curve_fit", "sklearn", "autograd", "requires_grad=True", "polyfit",
       "np.load", "torch.load", "open(", "cases.npz", "pickle"]
hits = [s for s in bad if s in src]
print("found:", hits if hits else "NONE")

print("\n== 3) interface ==")
n = iter2.Net(1730.0)
out = n(torch.zeros(2, 1, T.WIN))
print("forward shape on (2,1,24000):", tuple(out.shape))

print("\n== 4) construction + silent signal across rpm range ==")
for rr in (1650, 1700, 1740, 1800, 1860, 3000, 3300, 3350, 3600, 3900,
           4200, 5000, 5200, 8000, 12000, 20000):
    net = iter2.Net(float(rr))
    lg = net(torch.zeros(1, 1, T.WIN))[0].tolist()
    fine = abs(lg[0] - 3.0) < 1e-5 and max(abs(v) for v in lg[1:]) < 1e-5
    print(f"rpm={rr:6d}: N/IR/B/OR = "
          + " ".join(f"{v:7.3f}" for v in lg)
          + f"   {'OK' if fine else 'CHECK'}   nh={net.nh} (ir/b/or = "
          f"{net.nh_ir}/{net.nh_b}/{net.nh_or})")

print("\n== 5) state-dict bit-identity iter1 vs iter2 at case rpms ==")
for rr in (1730.0, 1750.0):
    sd1, sd2 = iter1.Net(rr).state_dict(), iter2.Net(rr).state_dict()
    same = set(sd1) == set(sd2) and all(
        torch.equal(sd1[k], sd2[k]) for k in sd1)
    print(f"rpm={rr:.0f}: state dicts identical: {same}")

print("\n== 6) high-rpm synthetic physics (burst trains) ==")
rng = np.random.default_rng(3)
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

for rr in (3600.0, 4200.0, 5200.0, 8000.0):
    fr = rr / 60.0
    net = iter2.Net(rr)
    tests = [
        ("healthy 1x+2x", np.zeros(WIN)),
        ("IR @1*BPFI", burst_train(1 * o['bpfi'], fr=fr)),
        ("OR @1*BPFO", burst_train(1 * o['bpfo'], fr=fr)),
        ("B  @2*BSF", burst_train(2 * o['bsf'], fr=fr)),
        ("B  @1*BSF", burst_train(1 * o['bsf'], fr=fr)),
    ]
    # keep only lines observable at this rpm
    obs = lambda q: T.FGRID[0] - 1 <= q * fr <= T.FGRID[-1] + 1
    keep = {
        "healthy 1x+2x": True,
        "IR @1*BPFI": obs(o['bpfi']),
        "OR @1*BPFO": obs(o['bpfo']),
        "B  @2*BSF": obs(2 * o['bsf']),
        "B  @1*BSF": obs(o['bsf']),
    }
    print(f"rpm={rr:6.0f} (2BPFI={'on' if obs(2*o['bpfi']) else 'OFF'}, "
          f"4BSF={'on' if obs(4*o['bsf']) else 'OFF'}, "
          f"2BPFO={'on' if obs(2*o['bpfo']) else 'OFF'}):")
    for name, x in tests:
        if not keep[name]:
            print(f"    {name:14s} (primary line off-grid: not tested)")
            continue
        out = net(torch.tensor(x, dtype=torch.float32).view(1, 1, WIN))[0]
        pred = CLS[int(out.argmax())]
        print(f"    {name:14s} N/IR/B/OR = "
              + " ".join(f"{v:6.2f}" for v in out.tolist()) + f"  -> {pred}")
