"""Test harness (separate from iter1.py): runs Net on the 6 cases several ways
and checks the forbidden-substring rules on iter1.py."""
import numpy as np
import torch
import t2w_base as tb
from iter1 import Net, _SecondHighestK

src = open("iter1.py").read()
banned = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize",
          "curve_fit", "sklearn", "autograd", "requires_grad=True", "polyfit",
          "np.load", "torch.load", "open(", "cases.npz", "pickle"]
hits = [b for b in banned if b in src]
print("forbidden substrings found in iter1.py:", hits if hits else "NONE (ok)")

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
CLASSES = tb.CLASSES
yname = {0: "Normal", 1: "IR", 2: "B", 3: "OR"}

def run(net, i):
    with torch.no_grad():
        return net(torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1),
                   return_scores=True)

print("\n-- per-window construction (each window at its own rpm) --")
correct = 0
for i in range(len(X)):
    net = Net(int(rpm[i]))
    out, sc = run(net, i)
    pred = CLASSES[int(out.argmax())]
    ok = (pred == yname[y[i]])
    correct += ok
    print(f"w{i} true={yname[y[i]]:>6s} rpm={int(rpm[i])} pred={pred:>6s} "
          f"logits N={out[0,0]:.2f} IR={out[0,1]:.2f} B={out[0,2]:.2f} OR={out[0,3]:.2f} "
          f"scores IR={sc[0,0]:.2f} B={sc[0,1]:.2f} OR={sc[0,2]:.2f}  {'OK' if ok else 'WRONG'}")
print(f"per-window rpm: {correct}/6 correct")

print("\n-- single Net(1750) for all windows --")
correct = 0
net = Net(1750)
for i in range(len(X)):
    out, sc = run(net, i)
    pred = CLASSES[int(out.argmax())]
    ok = (pred == yname[y[i]])
    correct += ok
    print(f"w{i} true={yname[y[i]]:>6s} rpm={int(rpm[i])} pred={pred:>6s} "
          f"N={out[0,0]:.2f} IR={out[0,1]:.2f} B={out[0,2]:.2f} OR={out[0,3]:.2f}  {'OK' if ok else 'WRONG'}")
print(f"Net(1750): {correct}/6 correct")

print("\n-- single Net(1730) for all windows --")
correct = 0
net = Net(1730)
for i in range(len(X)):
    out, sc = run(net, i)
    pred = CLASSES[int(out.argmax())]
    ok = (pred == yname[y[i]])
    correct += ok
    print(f"w{i} true={yname[y[i]]:>6s} rpm={int(rpm[i])} pred={pred:>6s} "
          f"N={out[0,0]:.2f} IR={out[0,1]:.2f} B={out[0,2]:.2f} OR={out[0,3]:.2f}  {'OK' if ok else 'WRONG'}")
print(f"Net(1730): {correct}/6 correct")

print("\n-- batched forward, shape contract (B,1,24000) -> (B,4) --")
net = Net(1750)
with torch.no_grad():
    xb = torch.tensor(X, dtype=torch.float32).unsqueeze(1)   # (6,1,24000)
    ob = net(xb)
print("batched out shape:", tuple(ob.shape))
print("batched preds:", [CLASSES[int(v)] for v in ob.argmax(dim=1)])

# sanity of the 2nd-highest block vs numpy
c = _SecondHighestK(5)
rng = np.random.default_rng(0)
x = rng.standard_normal((4000, 5))
with torch.no_grad():
    out = c(torch.tensor(x, dtype=torch.float32))[:, 0].numpy()
ref = np.sort(x, axis=1)[:, -2]
print("2nd-highest max abs err vs numpy:", float(np.abs(out - ref).max()))

# also at other speeds (transfer sanity): rpm sweep on the IR window
print("\n-- IR window (w0) scored by Net(rpm) over a speed sweep --")
for r in (1600, 1650, 1700, 1750, 1800, 1850, 1900):
    net = Net(r)
    with torch.no_grad():
        out = net(torch.tensor(X[0:1], dtype=torch.float32).unsqueeze(1))
    print(f"rpm={r}: N={out[0,0]:.2f} IR={out[0,1]:.2f} B={out[0,2]:.2f} OR={out[0,3]:.2f} -> "
          f"{CLASSES[int(out[0].argmax())]}")
