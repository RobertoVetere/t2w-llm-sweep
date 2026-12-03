"""Print the IR window's key rows (were truncated before) + sideband scan."""
import numpy as np
import torch
import torch.nn.functional as F
import t2w_base as T

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
o = T.fault_orders()
K = len(T.BANDS)


def zs_of(net, x):
    yy = torch.relu(net.fb(x))
    e = net.pool(net.absum(yy))
    z = torch.relu(net.fourier(e))
    B, Kc, _ = z.shape
    m = z.view(B * Kc, 1, -1)
    m = F.max_pool1d(m, T.NPH, T.NPH).view(B, Kc, net.F)
    return net.norm(m)


r = float(rpm[0])
net = T.HandNet(r)
x = torch.tensor(X[0], dtype=torch.float32).view(1, 1, WIN := T.WIN)
zs = zs_of(net, x)
fr = r / 60.0

def zrow(order):
    f0 = order * fr
    j = int(np.argmin(np.abs(T.FGRID - f0)))
    return [zs[0, k, j].item() for k in range(K)]

print(f"IR window (win 0, rpm {r:.0f}); TAU = {T.TAU}")
for name, ord_ in [("1BPFI", o['bpfi']), ("BPFI-FTF", o['bpfi'] - o['ftf']),
                   ("BPFI+FTF", o['bpfi'] + o['ftf']),
                   ("BPFI-2FTF", o['bpfi'] - 2 * o['ftf']),
                   ("BPFI+2FTF", o['bpfi'] + 2 * o['ftf']),
                   ("2BPFI", 2 * o['bpfi']), ("3BPFI", 3 * o['bpfi'])]:
    row = zrow(ord_)
    f0 = ord_ * fr
    print(f"  {name:11s} f={f0:7.2f} Hz  bands: " + "  ".join(f"{v:6.2f}" for v in row))

# scan the neighbourhood of 1BPFI (156.1 Hz) in the 1-3k and 3-6k bands
print("\nscan 140..175 Hz (band 1-3k | band 3-6k):")
for k in range(2):
    lo, hi = 140, 176
    seg = [zs[0, k, int(np.argmin(np.abs(T.FGRID - f)))].item() for f in T.FGRID[lo:hi]]
    ff = T.FGRID[lo:hi]
    top = np.argsort(seg)[::-1][:10]
    print(f"  band {T.BANDS[k]}: " + "  ".join(f"{ff[t]:.0f}Hz={seg[t]:.2f}" for t in top))

# FTF sideband scan in the full-band Hilbert envelope for win 0
n = len(X[0])
Xf = np.fft.fft(X[0])
h = np.zeros(n); h[0] = 1; h[1:n // 2] = 1; h[n // 2] = 1
e = np.abs(np.fft.ifft(Xf * h))
S = np.abs(np.fft.rfft(e)); f = np.fft.rfftfreq(n, 1.0 / T.FS)
m = (f >= 5) & (f <= 600)
fm, Sm = f[m], S[m]
z = (Sm - Sm.mean()) / (Sm.std() + 1e-12)
ftf = o['ftf'] * fr
bpfi = o['bpfi'] * fr
print(f"\nHilbert envelope, IR window: FTF={ftf:.2f} Hz, 1BPFI={bpfi:.2f} Hz")
for kside in range(-3, 4):
    fq = bpfi + kside * ftf
    if 5 <= fq <= 600:
        j = int(np.argmin(np.abs(fm - fq)))
        print(f"  sideband {kside:+d} FTF: {fq:7.2f} Hz  (grid {fm[j]:.1f})  z={z[j]:6.2f}")

# same scan for a healthy window (win 2)
Xf = np.fft.fft(X[2]); e = np.abs(np.fft.ifft(Xf * h))
S = np.abs(np.fft.rfft(e)); z = (S[5:601] - S[5:601].mean()) / (S[5:601].std() + 1e-12)
f2 = f[5:601]
print(f"Hilbert envelope, healthy win 2 (rpm {rpm[2]:.0f}):")
fr2 = rpm[2] / 60.0
ftf2 = o['ftf'] * fr2; bpfi2 = o['bpfi'] * fr2
for kside in range(-3, 4):
    fq = bpfi2 + kside * ftf2
    if 5 <= fq <= 600:
        j = int(np.argmin(np.abs(f2 - fq)))
        print(f"  sideband {kside:+d} FTF: {fq:7.2f} Hz  (grid {f2[j]:.1f})  z={z[j]:6.2f}")
