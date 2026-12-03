import torch, numpy as np
import t2w_base as tb
from iter1 import Net

d = np.load("cases.npz"); X = d["X"]
i = 2   # normal window, 1750 rpm
x = X[i].astype(np.float32)
xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
net = Net(1750)

with torch.no_grad():
    y = torch.relu(net.fb(xt))
    e_net = net.pool(net.absum(y)).numpy()[0]
    zt = torch.relu(net.fourier(torch.tensor(e_net, dtype=torch.float32)))
m_net = torch.nn.functional.max_pool1d(zt.view(5, 1, -1), tb.NPH, tb.NPH).numpy().reshape(5, -1)

# numpy envelope (float64)
L = (tb.WIN - tb.TAPS + 1) // tb.POOL
def env_np(k):
    lo, hi = tb.BANDS[k]
    h = tb.bandpass(lo, hi)
    yk = np.convolve(x, h, mode="valid")
    return np.abs(yk)[:L*tb.POOL].reshape(L, tb.POOL).mean(axis=1)

tt = np.arange(L) / tb.FENV
hann = np.hanning(L)
F = len(tb.FGRID)
P = np.zeros((F * tb.NPH, L))
for bi, f in enumerate(tb.FGRID):
    for j in range(tb.NPH):
        v = hann * np.cos(2*np.pi*f*tt - 2*np.pi*j/tb.NPH)
        P[bi*tb.NPH+j] = v - v.mean()*hann/hann.mean()
P /= hann.sum()

print("w2 envelope diff (net vs numpy float64), max abs per band:")
for k in range(5):
    print(f"  band {k}: {np.abs(env_np(k) - e_net[k]).max():.3e}   e_net max={e_net[k].max():.3e}  e_np max={env_np(k).max():.3e}")

print("\nnet m at bins 155..161 (around BPFI=157.94Hz):")
for k in range(5):
    print(f"  band {k}: " + " ".join(f"{m_net[k, j]:.4e}" for j in range(150, 157)))
i0 = int(np.where(np.abs(tb.FGRID - 157.94) <= 2.58)[0])
print("slot bins (f0=157.94, tol 2.58):", [f"{tb.FGRID[j]:.0f}Hz" for j in i0])
print("net m on slot bins per band:")
for k in range(5):
    print(f"  band {k}: " + " ".join(f"{m_net[k, j]:.4e}" for j in i0))

print("\nnet per-band mu/sd (biased) of m, band 0 and 4:")
for k in (0, 4):
    print(f"  band {k}: mu={m_net[k].mean():.4e} sd={m_net[k].std():.4e} sqrt(sd2+eps)={np.sqrt(m_net[k].var()+1e-5):.4e}")
    print(f"     z at 158Hz: {(m_net[k, 153]-m_net[k].mean())/np.sqrt(m_net[k].var()+1e-5):.3f}")

# numpy m from float64 envelope
for k in (0, 4):
    m = np.maximum(env_np(k) @ P.T, 0.0).reshape(F, tb.NPH).max(axis=1)
    print(f"  numpy band {k}: m[158]={m[153]:.4e} mu={m.mean():.4e} sd={m.std():.4e} z158(noe-eps)={(m[153]-m.mean())/m.std():.3f} z158(eps)={(m[153]-m.mean())/np.sqrt(m.var()+1e-5):.3f}")
