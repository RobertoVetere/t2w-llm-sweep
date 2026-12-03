"""Test tool (NOT part of the deliverable): run iter1.Net on the 6 case windows,
compare with v1, check batching and rpm robustness."""
import numpy as np
import torch
import t2w_base as T
from t2w_base import HandNet
from iter1 import Net

CLS = ["Normal", "IR", "B", "OR"]
d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']

ok = 0
print("per-window evaluation:")
for i in range(len(y)):
    rp = float(rpm[i])
    net = Net(rp).eval()
    x = torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        lg1 = net(x)[0].numpy()
        v1 = HandNet(rp)
        lg0 = v1(x)[0].numpy()
    pred = int(lg1.argmax())
    good = pred == int(y[i])
    ok += good
    print(f"case {i}: true={CLS[int(y[i])]:6s} pred={CLS[pred]:6s} "
          f"rpm={rp:6.0f}  v1 N/IR/B/OR={lg0.round(2)}  iter1={lg1.round(3)}  "
          f"IR-B-match={np.allclose(lg1[1:3], lg0[1:3], atol=1e-5)}  {'OK' if good else 'MISS'}")
print(f"accuracy: {ok}/6")

print("\nbatched evaluation (windows grouped by rpm):")
for rp in sorted(set(rpm.tolist())):
    idx = np.where(rpm == rp)[0]
    net = Net(float(rp)).eval()
    x = torch.tensor(X[idx], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        lg = net(x).numpy()
    for j, i in enumerate(idx):
        print(f"case {i}: rpm={rp} logits={lg[j].round(3)} pred={CLS[int(lg[j].argmax())]}")

print("\nrpm robustness (no crashes, sane outputs on synthetic noise):")
rng = np.random.default_rng(1)
for rp in (900, 1200, 1750, 2200, 2400):
    net = Net(rp).eval()
    x = torch.tensor(rng.normal(size=(1, 1, T.WIN)), dtype=torch.float32) * 0.01
    with torch.no_grad():
        lg = net(x)[0].numpy()
    print(f"rpm={rp:5d}  logits N/IR/B/OR = {lg.round(3)}  pred={CLS[int(lg.argmax())]}")
