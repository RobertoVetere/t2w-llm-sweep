"""Iteration-2 analysis (separate analysis script, allowed tooling).

Questions to answer before deciding whether any further change is physically
justified:
  1. Exact per-window, per-band z at every candidate line (BPFO, 2BPFO, BPFI,
     2BPFI, BSF, 2BSF, 4BSF, FTF, 1x, 2x) for all 6 windows -- measured with
     the net's own internal tensors (identical frontend in v1 and iter1).
  2. Structural bound: can the B score (v1's preserved template) ever outrun
     the IR score in a single-fault world, given harmonic decay?
  3. Synthetic "spin-modulated IR" fault (BPFI carrier + sidebands at
     BPFI +/- BSF) and an aggressive BPFI+BSF double-line: who wins?
  4. Margins (IR - TAU on the fault window; TAU - max fault score on healthy).
  5. Preservation: iter1 B/OR/Normal logits == v1 on all 6 windows.
"""
import numpy as np, torch
import t2w_base as tb
from t2w_base import HandNet, TAU, CLASSES, fault_orders, FGRID, BANDS
import iter1

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
o = fault_orders()

def internal_zs(net, xb):
    """Per-band post-LayerNorm z-scores (K, F) -- the exact tensor the slot
    selector reads."""
    with torch.no_grad():
        yy = torch.relu(net.fb(xb))
        e = net.pool(net.absum(yy))
        z = torch.relu(net.fourier(e))
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = torch.nn.functional.max_pool1d(m, net.NPH if hasattr(net, "NPH") else 8, 8)
        m = m.view(B, K, net.F)
        return net.norm(m).numpy()

freqs = {"BPFO": o["bpfo"], "2BPFO": 2 * o["bpfo"], "BPFI": o["bpfi"],
         "2BPFI": 2 * o["bpfi"], "BSF": o["bsf"], "2BSF": 2 * o["bsf"],
         "4BSF": 4 * o["bsf"], "FTF": o["ftf"], "1x": 1.0, "2x": 2.0}

print("== per-window z (max over slot bins, per band; band order 1-3k,3-6k,6-10k,10-16k,16-22k) ==")
allz = {}
for i in range(len(y)):
    fr = rpm[i] / 60.0
    net = iter1.Net(float(rpm[i]))
    zs = internal_zs(net, torch.tensor(X[i:i + 1], dtype=torch.float32).unsqueeze(1))[0]
    allz[i] = zs
    print(f"--- win {i}  y={CLASSES[y[i]]:6s} rpm={rpm[i]:.0f} fr={fr:.3f} Hz")
    for name, ord_ in freqs.items():
        f0 = ord_ * fr
        if not (5 <= f0 <= 600):
            continue
        idx = np.where(np.abs(FGRID - f0) <= 0.01 * f0 + 1.0)[0]
        row = " ".join(f"{BANDS[k][0]//1000}-{BANDS[k][1]//1000}k:{zs[k][idx].max():+5.1f}"
                       for k in range(len(BANDS)))
        print(f"  {name:5s} {f0:7.2f} Hz | {row}")

print("\n== structural bound (single-fault world, harmonic decay z_k <= z_1/2^(k-1)) ==")
# v1 B template: (1*z_2BSF + 1*z_4BSF + 0.5*z_BSF) / 2.5
z1 = 6.0   # example: a strong 1xBSF line
print(f"  with z_1BSF={z1:.0f}, decayed harmonics:  B <= ({z1/2:.0f} + {z1/4:.2f} + 0.5*{z1:.0f})/2.5 = {0.5*z1:.1f}")
print("  => B > TAU requires z_1BSF > 6 and B > IR only if z_BPFI < 0.5*z_1BSF (primary weaker than secondary: unphysical)")

print("\n== synthetic spin-modulated IR: healthy win 1, AM carrier BPFI + sidebands BPFI+/-BSF ==")
r = float(rpm[1]); fr = r / 60.0
t = np.arange(len(X[1])) / tb.FS
f_bpfi, f_bsf = o["bpfi"] * fr, o["bsf"] * fr
amp = 1.0 + 0.7 * np.cos(2 * np.pi * f_bpfi * t)
amp *= 1.0 + 0.3 * np.cos(2 * np.pi * f_bsf * t)   # sidebands at BPFI +/- BSF
net = iter1.Net(r)
with torch.no_grad():
    l = net(torch.tensor((X[1] * amp)[None, None], dtype=torch.float32)).numpy()[0]
print(f"  N/IR/B/OR = {l.round(3)}  -> {CLASSES[int(l.argmax())]}")

print("\n== aggressive double line: BPFI and standalone BSF both strongly modulated ==")
for dep in (0.8,):
    amp = 1.0 + dep * np.cos(2 * np.pi * f_bpfi * t) + dep * np.cos(2 * np.pi * f_bsf * t)
    with torch.no_grad():
        l = net(torch.tensor((X[1] * amp)[None, None], dtype=torch.float32)).numpy()[0]
    print(f"  depth {dep}: N/IR/B/OR = {l.round(3)}  -> {CLASSES[int(l.argmax())]}")

print("\n== pure ball fault: standalone 2xBSF line (v1's B signature) ==")
for dep in (0.5, 0.8, 1.0):
    amp = 1.0 + dep * np.cos(2 * np.pi * 2 * f_bsf * t)
    with torch.no_grad():
        l = net(torch.tensor((X[1] * amp)[None, None], dtype=torch.float32)).numpy()[0]
    print(f"  depth {dep}: N/IR/B/OR = {l.round(3)}  -> {CLASSES[int(l.argmax())]}")

print("\n== pure outer race: BPFO line ==")
for dep in (0.5, 0.8, 1.0):
    amp = 1.0 + dep * np.cos(2 * np.pi * o["bpfo"] * fr * t)
    with torch.no_grad():
        l = net(torch.tensor((X[1] * amp)[None, None], dtype=torch.float32)).numpy()[0]
    print(f"  depth {dep}: N/IR/B/OR = {l.round(3)}  -> {CLASSES[int(l.argmax())]}")

print("\n== margins on the 6 real windows ==")
for i in range(len(y)):
    fr = rpm[i] / 60.0
    v1 = HandNet(float(rpm[i])); n1 = iter1.Net(float(rpm[i]))
    xb = torch.tensor(X[i:i + 1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        l1 = v1(xb).numpy()[0]; l2 = n1(xb).numpy()[0]
    ok = np.allclose(l1[[0, 2, 3]], l2[[0, 2, 3]], atol=1e-6)
    print(f"win {i} {CLASSES[y[i]]:6s}: v1  {l1.round(3)}  iter1 {l2.round(3)}  "
          f"B/OR/N preserved={ok}  winner v1={CLASSES[int(l1.argmax())]} iter1={CLASSES[int(l2.argmax())]}")
    if y[i] == 1:
        print(f"   margin: IR - TAU = {l2[1]-TAU:+.2f}   IR - B = {l2[1]-l2[2]:+.2f}")
    else:
        print(f"   margin: TAU - max(IR,B,OR) = {TAU - max(l2[1], l2[2], l2[3]):+.2f}")

print("\n== IR window robustness: evaluated at neighbouring rpm (slot tolerance test) ==")
n0 = iter1.Net(1730.0)
for r in (1700, 1715, 1730, 1745, 1760, 1780):
    nr = iter1.Net(float(r))
    with torch.no_grad():
        l = nr(torch.tensor(X[0:1], dtype=torch.float32).unsqueeze(1)).numpy()[0]
    print(f"  built at {r:5.0f} rpm: N/IR/B/OR = {l.round(3)} -> {CLASSES[int(l.argmax())]}")
