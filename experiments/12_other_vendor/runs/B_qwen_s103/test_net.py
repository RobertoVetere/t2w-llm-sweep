"""Run iter1.Net on the 6 cases and compare with t2w_base.HandNet (v1)."""
import numpy as np
import torch
import sys
sys.path.insert(0, ".")
import t2w_base
import iter1

data = np.load("cases.npz")
X = data["X"].astype(np.float32)
y = data["y"]
rpms = data["rpm"]
names = ["Normal", "IR", "B", "OR"]

xb = torch.tensor(X, dtype=torch.float32).unsqueeze(1)

net1 = iter1.Net(0.0)  # placeholder to be rebuilt per rpm below? No: build per case.
# The Net depends on rpm; build one per case and run individually, then check shapes.
print("iter1.Net(rpm=1750) n_params =", sum(p.numel() for p in iter1.Net(1750).parameters()))

preds, scores = [], []
for n in range(6):
    net = iter1.Net(float(rpms[n]))
    with torch.no_grad():
        out, sc = net(xb[n:n + 1], return_scores=True)
    preds.append(int(out.argmax(1)))
    scores.append(sc[0].tolist())
    print(f"w{n} true={names[int(y[n])]:6s} pred={names[preds[-1]]:6s} "
          f"logits={[round(v,2) for v in out[0].tolist()]}  IR/B/OR={[round(v,2) for v in sc[0].tolist()]}")

# confusion
n_ok = sum(int(y[n]) == preds[n] for n in range(6))
print(f"accuracy {n_ok}/6")

print("\n--- v1 (HandNet) on the same windows ---")
for n in range(6):
    net = t2w_base.HandNet(float(rpms[n]))
    with torch.no_grad():
        out, sc = net(xb[n:n + 1], return_scores=True)
    print(f"w{n} true={names[int(y[n])]:6s} pred={names[int(out.argmax(1))]:6s} "
          f"IR/B/OR={[round(v,2) for v in sc[0].tolist()]}")

# extra sanity: other speeds, batch=2
net = iter1.Net(1200.0)
xb2 = torch.randn(2, 1, 24000)
with torch.no_grad():
    o2 = net(xb2)
print("\nshape check @1200 rpm:", tuple(o2.shape))
net = iter1.Net(3000.0)
with torch.no_grad():
    o3 = net(xb2)
print("shape check @3000 rpm:", tuple(o3.shape))
