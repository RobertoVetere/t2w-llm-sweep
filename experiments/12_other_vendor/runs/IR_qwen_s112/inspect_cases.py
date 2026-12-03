"""Throwaway inspection of cases.npz (separate analysis script; not part of the network)."""
import numpy as np, torch
from t2w_base import HandNet, fault_orders, FGRID, BANDS, FS, POOL, TAPS

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
print("keys:", list(d.keys()))
print("X", X.shape, X.dtype, "y", y, y.dtype, "rpm", rpm)
o = fault_orders()
print("orders:", o)
fr = rpm[0] / 60.0
print("BPFI Hz at 1730:", o["bpfi"] * 1730 / 60, " BPFO:", o["bpfo"] * 1730 / 60,
      " BSF:", o["bsf"] * 1730 / 60, " FTF:", o["ftf"] * 1730 / 60)

# quick stats per window
for i in range(len(y)):
    x = X[i]
    print(f"win {i} y={y[i]} rpm={rpm[i]:.0f}  rms={np.sqrt((x**2).mean()):.4f} "
          f"min={x.min():.2f} max={x.max():.2f} std={x.std():.4f}")

# run v1 per-window with its own rpm
for i in range(len(y)):
    net = HandNet(float(rpm[i]))
    with torch.no_grad():
        out, sc = net(torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1), return_scores=True)
    print(f"win {i} y={y[i]} v1 logits N/IR/B/OR = {out.numpy()[0]}  sc(B,OR)={sc.numpy()[0,1:]}, sc0={sc.numpy()[0,0]}")
