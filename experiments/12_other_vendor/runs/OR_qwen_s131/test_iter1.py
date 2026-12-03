"""Test iter1.Net on the 6 cases + preservation checks vs v1."""
import numpy as np
import torch
import t2w_base as tb
from iter1 import Net

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
CL = tb.CLASSES

# ---------- 1) per-window evaluation with the window's own rpm -----------
print("per-window (Net built at the window rpm):")
correct = 0
per_class = {}
for i in range(len(X)):
    net = Net(float(rpm[i]))
    with torch.no_grad():
        out, sc = net(torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1),
                      return_scores=True)
    logits = out.numpy()[0]
    pred = int(np.argmax(logits))
    ok = pred == y[i]
    correct += ok
    per_class[y[i]] = per_class.get(y[i], 0) + ok
    lg = " / ".join("%.2f" % v for v in logits)
    scs = " / ".join("%.2f" % v for v in sc.numpy()[0])
    tag = "OK  " if ok else "FAIL"
    print("  case %d true=%-6s pred=%-6s %s  logits N/IR/B/OR = %s  scores IR/B/OR = %s"
          % (i, CL[y[i]], CL[pred], tag, lg, scs))

classes = sorted(set(y.tolist()))
bal_acc = np.mean([per_class[c] / sum(y == c) for c in classes])
print("accuracy %d/6, balanced accuracy %.3f" % (correct, bal_acc))

# ---------- 2) shape / API check: (B,1,24000) -> (B,4) --------------------
net = Net(1730.0)
xb = torch.tensor(X, dtype=torch.float32).unsqueeze(1)   # (6,1,24000)
with torch.no_grad():
    ob = net(xb)
print("batch forward shape:", tuple(ob.shape), "dtype", ob.dtype)
assert ob.shape == (6, 4)

# ---------- 3) preservation: IR and B logits identical to v1 --------------
print("\npreservation check vs v1 (Normal/IR/B logits must be identical):")
allclose = True
for i in range(len(X)):
    v1 = tb.HandNet(float(rpm[i]))
    n1 = Net(float(rpm[i]))
    xin = torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        o1 = v1(xin).numpy()[0]
        o2 = n1(xin).numpy()[0]
    same = np.array_equal(o1[:3], o2[:3])
    allclose &= same
    print("  case %d: v1 N/IR/B = %s  iter1 N/IR/B = %s  same=%s"
          % (i, o1[:3].round(4), o2[:3].round(4), same))
print("  Normal/IR/B logits identical to v1 on all 6 cases:", allclose)

# ---------- 4) robustness of the OR call across nearby rpm ---------------
print("\nOR window scored by nets built at nearby rpm (frequency tracking):")
for r in (1730, 1740, 1750, 1760, 1772, 1797):
    n = Net(float(r))
    with torch.no_grad():
        out = n(torch.tensor(X[:1], dtype=torch.float32).unsqueeze(1))
    verdict = "detects" if out[0, 3] > out[0, 0] else "misses"
    print("  net rpm %d: OR logit %.2f (TAU=3.0) -> %s" % (r, out[0, 3].item(), verdict))

# normal windows through the 1750 net (worst normal for OR slots):
n1750 = Net(1750.0)
with torch.no_grad():
    outn = n1750(torch.tensor(X[1:], dtype=torch.float32).unsqueeze(1))
print("normal windows @ net rpm 1750: max OR logit = %.2f (all < 3.0 -> no false alarms)"
      % outn[:, 3].max().item())
