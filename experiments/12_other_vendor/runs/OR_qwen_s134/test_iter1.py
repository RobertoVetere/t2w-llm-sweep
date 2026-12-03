"""Verify iter1.Net on the 6 cases + preservation of v1's IR/B behaviour + token rules."""
import numpy as np
import torch
import t2w_base as tb
from t2w_base import HandNet
import iter1

names = tb.CLASSES
d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]

# --- forbidden token check on iter1.py source -------------------------------
src = open("iter1.py").read()
bad = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize",
       "curve_fit", "sklearn", "autograd", "requires_grad=True", "polyfit",
       "np.load", "torch.load", "open(", "cases.npz", "pickle"]
hits = [b for b in bad if b in src]
print("forbidden tokens in iter1.py:", hits if hits else "none")

# --- per-case predictions ----------------------------------------------------
print("\nwin | true    pred    | logits N / IR / B / OR | scores IR / B / OR")
ok = 0
for i in range(len(X)):
    r = float(rpm[i])
    x1 = torch.tensor(X[i:i + 1], dtype=torch.float32).unsqueeze(1)
    o1, s1 = HandNet(r)(x1, return_scores=True)          # v1 reference
    o2, s2 = iter1.Net(r)(x1, return_scores=True)        # iter1
    same_irb = np.allclose(o1[0, 1:3].numpy(), o2[0, 1:3].numpy(), atol=1e-5)
    p = int(o2[0].argmax())
    ok += p == int(y[i])
    tn, pn = names[int(y[i])], names[p]
    lg = [o2[0, c].item() for c in range(4)]
    sc = [s2[0, c].item() for c in range(3)]
    print(f"  {i}  | {tn:7s} {pn:7s} | {lg[0]:5.2f} / {lg[1]:4.2f} / {lg[2]:4.2f} / {lg[3]:5.2f} "
          f"| {sc[0]:5.2f} / {sc[1]:4.2f} / {sc[2]:5.2f}  IR,B == v1: {same_irb}")
print(f"\naccuracy: {ok}/6")

# --- robustness: evaluate each window with Net at several other speeds ------
print("\nrpm-mismatch sanity (same windows, Net built at other speeds):")
for r in (1730, 1750, 1772, 1797):
    net = iter1.Net(r)
    with torch.no_grad():
        xb = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        out = net(xb)
    pred = [names[int(p)] for p in out.argmax(1).tolist()]
    print(f"  Net({r}): " + " ".join(f"{p:6s}" for p in pred) + "   (true: OR, then 5x Normal)")

# --- batch mode check ---------------------------------------------------------
net = iter1.Net(1750.0)
xb = torch.tensor(X[:2], dtype=torch.float32).unsqueeze(1)
out = net(xb)
print("\nbatch (2,1,24000) ->", tuple(out.shape), "preds:", [names[int(p)] for p in out.argmax(1).tolist()])
