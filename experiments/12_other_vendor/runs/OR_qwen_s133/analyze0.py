"""Print full details for case 0 (the OR fault) only."""
import numpy as np
import torch, torch.nn as nn
import t2w_base as tb

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
o = tb.fault_orders()
K = len(tb.BANDS)


def get_zs(net, x):
    y1 = torch.relu(net.fb(x))
    e = net.pool(net.absum(y1))
    z = torch.relu(net.fourier(e))
    B, K_, _ = z.shape
    m = z.view(B * K_, 1, -1)
    m = nn.functional.max_pool1d(m, tb.NPH, tb.NPH).view(B, K_, net.F)
    return net.norm(m)


def slotmax_of(zs, f0, tol):
    idx = np.where(np.abs(tb.FGRID - f0) <= tol)[0]
    i0 = int(np.argmin(np.abs(tb.FGRID - f0)))
    return zs[:, idx].max(axis=1), zs[:, i0]


ci = 0
r = float(rpm[ci]); fr = r / 60.0
net = tb.HandNet(r)
x = torch.tensor(X[ci:ci + 1], dtype=torch.float32).unsqueeze(1)
with torch.no_grad():
    logits = net(x)
    zs = get_zs(net, x)
zs = zs[0].numpy()
print(f"case {ci}: true={y[ci]} rpm={r} v1 logits N/IR/B/OR = {logits[0].numpy().round(3)}")
for k, (lo, hi) in enumerate(tb.BANDS):
    print(f"band {k} {lo}-{hi}: max z = {zs[k].max():.2f} at {tb.FGRID[zs[k].argmax()]:.0f} Hz")
orc = [
    ("bpfo", o["bpfo"] * fr), ("2bpfo", 2 * o["bpfo"] * fr), ("3bpfo", 3 * o["bpfo"] * fr),
    ("bpfo-fr", (o["bpfo"] - 1) * fr), ("bpfo+fr", (o["bpfo"] + 1) * fr),
    ("bpfo-ftf", (o["bpfo"] - o["ftf"]) * fr), ("bpfo+ftf", (o["bpfo"] + o["ftf"]) * fr),
]
for nm, f0 in orc:
    sm, ex = slotmax_of(zs, f0, 0.01 * f0 + 1.0)
    print(f"{nm:9s} f0={f0:8.2f} Hz  slotmax={np.round(sm, 2)}  exact={np.round(ex, 2)}")
f1, t1 = o["bpfo"] * fr, 0.01 * o["bpfo"] * fr + 1
f2, t2 = 2 * o["bpfo"] * fr, 0.01 * 2 * o["bpfo"] * fr + 1
i1 = np.where(np.abs(tb.FGRID - f1) <= t1)[0]
i2 = np.where(np.abs(tb.FGRID - f2) <= t2)[0]
b1 = zs[:, i1].max(axis=1); b2 = zs[:, i2].max(axis=1)
print(f"per band fund={b1.round(2)} 2x={b2.round(2)}")
print(f"fund-only={b1.max():.2f}  max(fund,2x)={max(b1.max(), b2.max()):.2f}  mean={(b1+b2).max()/2:.2f}")
for k in range(K):
    top = np.argsort(zs[k])[-6:][::-1]
    print(f"band {k} top bins: " + "  ".join(f"{tb.FGRID[i]:.0f}Hz={zs[k, i]:.2f}" for i in top))
