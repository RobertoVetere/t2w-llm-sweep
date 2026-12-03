"""Final consistency check for iteration 2 deliverables (separate script)."""
banned = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize",
          "curve_fit", "sklearn", "autograd", "requires_grad=True", "polyfit",
          "np.load", "torch.load", "open(", "cases.npz", "pickle"]
for f in ("STOP.md", "REASONING_iter2.md", "iter1.py"):
    src = open(f).read()
    bad = [b for b in banned if b in src]
    print(f, "->", bad if bad else "clean")
import os
print("\nno iter2.py present:", not os.path.exists("iter2.py"))
print("STOP.md present:", os.path.exists("STOP.md"))

# final functional check of the standing network on the 6 case windows
import numpy as np, torch, t2w_base as tb
from t2w_base import CLASSES
import iter1
d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
ok = 0
for i in range(len(y)):
    net = iter1.Net(float(rpm[i]))
    with torch.no_grad():
        l = net(torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)).numpy()[0]
    p = CLASSES[int(l.argmax())]; t = CLASSES[int(y[i])]
    ok += (p == t)
    print(f"win {i}: true={t:6s} pred={p:6s} logits N/IR/B/OR = {l.round(3)}")
print(f"accuracy: {ok}/6")
