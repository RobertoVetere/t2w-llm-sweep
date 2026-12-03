import torch, numpy as np
import t2w_base as tb
from iter1 import Net

d = np.load("cases.npz"); X = d["X"]
x = X[0].astype(np.float32)
xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
net = Net(1750)

with torch.no_grad():
    y = torch.relu(net.fb(xt))
    e_net = net.pool(net.absum(y)).numpy()[0]                 # (K, L)
    zt = torch.relu(net.fourier(torch.tensor(e_net, dtype=torch.float32)))
m_net = torch.nn.functional.max_pool1d(zt.view(5, 1, -1), tb.NPH, tb.NPH).numpy().reshape(5, -1)

L = (tb.WIN - tb.TAPS + 1) // tb.POOL
tt = np.arange(L) / tb.FENV
hann = np.hanning(L)
F = len(tb.FGRID)
P = np.zeros((F * tb.NPH, L))
for i, f in enumerate(tb.FGRID):
    for j in range(tb.NPH):
        v = hann * np.cos(2*np.pi*f*tt - 2*np.pi*j/tb.NPH)
        P[i*tb.NPH+j] = v - v.mean()*hann/hann.mean()
P /= hann.sum()

print("envelope diff per band (max abs | e_net max | e_np max):")
for k, (lo, hi) in enumerate(tb.BANDS):
    h = tb.bandpass(lo, hi)
    yk = np.abs(np.convolve(x, h, mode="valid"))
    e_np = yk[:L*tb.POOL].reshape(L, tb.POOL).mean(axis=1)
    print(f"  band {k} {lo}-{hi}: {np.abs(e_np - e_net[k]).max():.6e} | {e_net[k].max():.4e} | {e_np.max():.4e}")

print("\nfourier-magnitude diff per band (max abs) | m at bin158 net | np:")
m_np = np.maximum(e_net @ P.T, 0.0).reshape(5, F, tb.NPH).max(axis=2)
i158 = int(np.where(tb.FGRID == 158.0)[0][0])
for k in range(5):
    print(f"  band {k}: {np.abs(m_np[k] - m_net[k]).max():.6e} | {m_net[k, i158]:.4e} | {m_np[k, i158]:.4e}")

print("\nper-band m stats net (mean/std/max):")
for k in range(5):
    print(f"  band {k}: {m_net[k].mean():.4e} {m_net[k].std():.4e} {m_net[k].max():.4e}")
print("per-band m stats np (mean/std/max):")
for k in range(5):
    print(f"  band {k}: {m_np[k].mean():.4e} {m_np[k].std():.4e} {m_np[k].max():.4e}")
