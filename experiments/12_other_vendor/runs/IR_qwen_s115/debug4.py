import torch, numpy as np
import t2w_base as tb
from iter1 import Net

d = np.load("cases.npz"); X = d["X"]

tt_cache = {}
def m_of(x, net):
    xt = torch.tensor(x[None, None], dtype=torch.float32)
    with torch.no_grad():
        y = torch.relu(net.fb(xt))
        e = net.pool(net.absum(y))
        zt = torch.relu(net.fourier(e))
    return torch.nn.functional.max_pool1d(zt.view(5, 1, -1), tb.NPH, tb.NPH).numpy().reshape(5, -1)

net1750 = Net(1750)
for i in (0, 2, 5):
    m = m_of(X[i], net1750)
    print(f"\nwindow {i} (y label, rpm from file): per-band z at BPFI slot (f0={5.41522*1750/60:.2f} Hz, tol 2.58):")
    idx = np.where(np.abs(tb.FGRID - 5.41522*1750/60.0) <= 0.01*5.41522*1750/60.0 + 1.0)[0]
    for k in range(5):
        mu, sd = m[k].mean(), m[k].std()
        zslot = ((m[k, idx] - mu) / np.sqrt(m[k].var() + 1e-5)).max()
        print(f"  band {k}: m_slot={m[k, idx].max():.4e} mu={mu:.4e} sd={sd:.4e} -> z={zslot:.3f}")
