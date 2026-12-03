import numpy as np, torch
from t2w_base import HandNet, fault_orders, FGRID, BANDS, NPH

cases = np.load("cases.npz")
X = cases["X"]; y = cases["y"]; rpm = cases["rpm"]
o = fault_orders()

def env_mods(net, x):
    with torch.no_grad():
        yv = torch.relu(net.fb(x))
        e = net.pool(net.absum(yv))
        z = torch.relu(net.fourier(e))
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = torch.nn.functional.max_pool1d(m, NPH, NPH).view(B, K, net.F)
        zs = net.norm(m)
    return m, zs

for i in [0, 1]:
    r = int(round(float(rpm[i]))); fr = r / 60.0
    net = HandNet(r)
    x = torch.tensor(X[i][None, None, :], dtype=torch.float32)
    m, zs = env_mods(net, x)
    print(f"===== case {i} true={int(y[i])} rpm={r}: band 0 dense (mod / z), f from 5..300 Hz")
    mm = m[0, 0].numpy(); zz = zs[0, 0].numpy()
    for f0 in range(5, 300, 5):
        row = []
        for f in range(f0, min(f0 + 5, 300)):
            j = f - 5
            row.append(f"{f}:{mm[j]:.4f}/{zz[j]:+.1f}")
        print("  " + " ".join(row))
