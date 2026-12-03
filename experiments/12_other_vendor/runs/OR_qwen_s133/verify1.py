"""Verify iter1.Net on the 6 cases and compare IR/B logits with v1."""
import numpy as np
import torch
import t2w_base as tb
import iter1

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
CLASSES = ["Normal", "IR", "B", "OR"]

ok = True
preds = []
for ci in range(len(X)):
    r = float(rpm[ci])
    new = iter1.Net(r)
    old = tb.HandNet(r)
    x = torch.tensor(X[ci:ci + 1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        lo_new, sc_new = new(x, return_scores=True)
        lo_old = old(x)
    p = int(lo_new.argmax(1))
    preds.append(p)
    match_irb = bool(np.allclose(lo_new[0, 1:3].numpy(), lo_old[0, 1:3].numpy(), atol=1e-5))
    ok &= match_irb and (p == y[ci])
    print(f"case {ci}: true={CLASSES[y[ci]]:6s} pred={CLASSES[p]:6s} "
          f"new logits N/IR/B/OR={lo_new[0].numpy().round(3)} "
          f"| v1 logits={lo_old[0].numpy().round(3)} | IR,B identical to v1: {match_irb}")

acc = float(np.mean(np.array(preds) == y))
print("\naccuracy:", acc)
print("ALL OK" if ok else "PROBLEM")

# extra sanity: other rpm values (geometry/speed portability) and noise windows
rng = np.random.default_rng(0)
for r in (1500, 1800, 2500, 3400):
    net = iter1.Net(r)
    x = torch.tensor(rng.normal(0, 1e-3, (2, 24000)), dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        lo, sc = net(x, return_scores=True)
    print(f"rpm={r}: noise window -> logits={lo[0].numpy().round(3)} "
          f"(Normal wins: {int(lo[0].argmax()) == 0})")
