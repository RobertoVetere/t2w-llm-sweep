"""Analysis of the 6 cases with the v1 network (allowed: separate analysis script)."""
import numpy as np
import torch
import torch.nn.functional as F
import t2w_base as tb
from t2w_base import HandNet, BANDS, FGRID, TAPS, POOL, WIN, NPH

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
names = tb.CLASSES

print("=== v1 predictions ===")
for i in range(len(X)):
    net = HandNet(float(rpm[i]))
    xb = torch.tensor(X[i:i + 1], dtype=torch.float32).unsqueeze(1)
    out, sc = net(xb, return_scores=True)
    print(i, "true=", names[int(y[i])], "pred=", names[int(out[0].argmax())],
          "logits N/IR/B/OR =", np.round(out[0].numpy(), 3).tolist(),
          "scores [IR,B,_] =", np.round(sc[0].numpy(), 3).tolist(),
          "rpm=", rpm[i])

print()
print("=== envelope z-spectra: top bins per band, and z at characteristic orders ===")
o = tb.fault_orders()
print("orders:", {k: round(v, 3) for k, v in o.items()})
for i in range(len(X)):
    net = HandNet(float(rpm[i]))
    xb = torch.tensor(X[i:i + 1], dtype=torch.float32).unsqueeze(1)
    yv = torch.relu(net.fb(xb))
    e = net.pool(net.absum(yv))
    z = torch.relu(net.fourier(e))
    B, K, _ = z.shape
    m = F.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, len(FGRID))
    zs = net.norm(m)
    fr = float(rpm[i]) / 60.0
    print(f"--- window {i} (true {names[int(y[i])]}, {rpm[i]} rpm) ---")
    for k in range(len(BANDS)):
        lo, hi = BANDS[k]
        z_ = zs[0, k].numpy()
        top = np.argsort(z_)[::-1][:6]
        s = ", ".join(f"{FGRID[j]:.0f}Hz z={z_[j]:.1f}" for j in top)
        print(f"  band {lo}-{hi}: {s}")
    for lab, ord_ in [("BPFO", o["bpfo"]), ("2BPFO", 2 * o["bpfo"]), ("3BPFO", 3 * o["bpfo"]),
                      ("BPFI", o["bpfi"]), ("3BPFI", 3 * o["bpfi"]),
                      ("BPFI-1", o["bpfi"] - 1), ("BPFI+1", o["bpfi"] + 1),
                      ("BSF", o["bsf"]), ("2BSF", 2 * o["bsf"]), ("4BSF", 4 * o["bsf"]),
                      ("FTF", o["ftf"]), ("1x", 1.0), ("2x", 2.0)]:
        f0 = ord_ * fr
        idx = int(np.argmin(np.abs(FGRID - f0)))
        best = zs[0, :, idx].max().item()
        bidx = int(zs[0, :, idx].argmax())
        print(f"  z@{lab}({f0:7.1f}Hz): max {best:6.2f}  (band {BANDS[bidx]})")
    print()
