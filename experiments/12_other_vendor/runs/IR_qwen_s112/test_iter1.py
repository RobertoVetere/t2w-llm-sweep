"""Validation of iter1.Net (separate test script, allowed tooling).
- correctness on the 6 cases
- B/OR logits bit-identical to v1 (preservation requirement)
- rpm sweep: no false IR on healthy windows; IR window still caught off-speed
- synthetic AM sanity: modulating a healthy window at BPFI/BPFO/2xBSF should
  light up exactly the IR/OR/B detector
"""
import numpy as np, torch
from t2w_base import HandNet, TAU, CLASSES, fault_orders
from iter1 import Net

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
o = fault_orders()

print("== on the 6 cases (each window at its own rpm) ==")
all_ok = True
for i in range(len(y)):
    v1 = HandNet(float(rpm[i]))
    n1 = Net(float(rpm[i]))
    xb = torch.tensor(X[i:i + 1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        l_v1 = v1(xb).numpy()[0]
        l_n1, sc = n1(xb, return_scores=True)
        l_n1 = l_n1.numpy()[0]
    p_v1, p_n1 = CLASSES[int(l_v1.argmax())], CLASSES[int(l_n1.argmax())]
    diff_bo = float(np.max(np.abs(l_v1[[2, 3]] - l_n1[[2, 3]])))
    diff_n = float(abs(l_v1[0] - l_n1[0]))
    okc = (p_n1 == CLASSES[y[i]])
    all_ok &= okc and (diff_bo == 0.0) and (diff_n == 0.0)
    print(f"win {i} true={CLASSES[y[i]]:6s} rpm={rpm[i]:5.0f}  "
          f"v1  N/IR/B/OR = {l_v1.round(3)} -> {p_v1:6s} | "
          f"iter1 N/IR/B/OR = {l_n1.round(3)} -> {p_n1:6s} | "
          f"B/OR|diff|={diff_bo:.1e} N|diff|={diff_n:.1e}  {'OK' if okc else '** MISS **'}")
print("all cases correct AND B/OR/Normal logits identical to v1:", all_ok)

print("\n== rpm sweep 1500-2000: healthy windows, IR logit must stay < TAU ==")
worst = -1.0
for r in range(1500, 2001, 10):
    n1 = Net(float(r))
    xb = torch.tensor(X[1:6], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        l = n1(xb).numpy()
    worst = max(worst, float(l[:, 1].max()))
    if l[:, 1].max() >= TAU:
        print("  ** FALSE IR at rpm", r, l[:, 1])
print(f"worst healthy IR logit over 1500-2000 rpm: {worst:.3f}  (TAU = {TAU})")

print("\n== IR window (win 0) at 1730 and 1750 rpm ==")
for r in (1730, 1750):
    n1 = Net(float(r))
    xb = torch.tensor(X[0:1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        l = n1(xb).numpy()[0]
    print(f"  rpm {r}: N/IR/B/OR = {l.round(3)}  -> {CLASSES[int(l.argmax())]}  "
          f"IR>{TAU}: {bool(l[1] > TAU)}  IR>B: {bool(l[1] > l[2])}")

print("\n== synthetic sanity: AM a healthy window (win 1) at candidate rates ==")
r = float(rpm[1]); fr = r / 60.0
t = np.arange(len(X[1])) / 48000.0
for name, order in [("BPFI (expect IR)", o["bpfi"]),
                    ("BPFO (expect OR)", o["bpfo"]),
                    ("2xBSF (expect B)", 2 * o["bsf"]),
                    ("2x shaft (expect Normal)", 2.0)]:
    xm = X[1] * (1.0 + 0.8 * np.cos(2 * np.pi * order * fr * t))
    n1 = Net(r)
    with torch.no_grad():
        l = n1(torch.tensor(xm[None, None], dtype=torch.float32)).numpy()[0]
    print(f"  AM at {name:26s}: N/IR/B/OR = {l.round(3)}  -> {CLASSES[int(l.argmax())]}")
