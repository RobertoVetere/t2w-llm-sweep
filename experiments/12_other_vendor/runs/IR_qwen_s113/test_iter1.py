"""Test script (separate from the delivered network): run Net on the 6 cases,
compare B/OR logits against v1 to verify preservation, and self-check the
forbidden-substring rule on iter1.py."""
import numpy as np
import torch
import t2w_base as T
import iter1

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
CLS = ["Normal", "IR", "B", "OR"]

print(f"{'win':>3} {'true':>5} {'rpm':>5} | {'N':>6} {'IR':>6} {'B':>6} {'OR':>6} | pred   | v1 B/OR logits")
ok = 0
maxdiff = 0.0
for i in range(len(X)):
    r = float(rpm[i])
    x = torch.tensor(X[i], dtype=torch.float32).view(1, 1, T.WIN)
    out = iter1.Net(r)(x)[0]          # (4,)
    out1 = T.HandNet(r)(x)[0]         # (4,)
    pred = CLS[int(out.argmax())]
    match = (pred == CLS[int(y[i])])
    ok += match
    maxdiff = max(maxdiff, abs(out[0].item() - out1[0].item()),
                  abs(out[2].item() - out1[2].item()),
                  abs(out[3].item() - out1[3].item()))
    print(f"{i:>3} {int(y[i]):>5} {r:>5.0f} | "
          + " ".join(f"{v:6.2f}" for v in out.tolist())
          + f" | {pred:6s}{'  OK' if match else '  MISS'} | {out1[2]:6.2f} / {out1[3]:6.2f}")
print(f"\naccuracy on the 6 cases: {ok}/6")
print("max |logit(iter1) - logit(v1)| on Normal/B/OR rows:", maxdiff)

# self-check forbidden substrings in iter1.py
src = open('iter1.py').read()
bad = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize",
       "curve_fit", "sklearn", "autograd", "requires_grad=True", "polyfit",
       "np.load", "torch.load", "open(", "cases.npz", "pickle"]
hits = [s for s in bad if s in src]
print("forbidden substrings found in iter1.py:", hits if hits else "NONE")

# interface checks
n = iter1.Net(1730.0)
out = n(torch.zeros(2, 1, T.WIN))
print("forward shape on (2,1,24000):", tuple(out.shape), "order Normal,IR,B,OR")

# robustness of the bin selection over a plausible rpm range (same machine)
fr0 = 1740 / 60.0
o = T.fault_orders()
for rr in (1650, 1700, 1740, 1800, 1860):
    net = iter1.Net(rr)
    xz = torch.zeros(1, 1, T.WIN)
    logits = net(xz)[0]
    print(f"rpm={rr}: silent-signal logits (expect N=3.0, others ~0): "
          + " ".join(f"{v:5.2f}" for v in logits.tolist()))
