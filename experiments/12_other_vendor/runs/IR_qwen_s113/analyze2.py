"""Compact: per-window z at BPFI / 2BPFI in the network's band z-space."""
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


print('win true  rpm   | z(BPFI) per band                 | z(2BPFI) per band                | band max-z')
for i in range(len(X)):
    r = float(rpm[i])
    net = T.HandNet(r)
    x = torch.tensor(X[i], dtype=torch.float32).view(1, 1, T.WIN)
    zs = zs_of(net, x)
    fr = r / 60.0
    j1 = int(np.argmin(np.abs(T.FGRID - o['bpfi'] * fr)))
    j2 = int(np.argmin(np.abs(T.FGRID - 2 * o['bpfi'] * fr)))
    z1 = ' '.join(f'{zs[0, k, j1].item():5.2f}' for k in range(K))
    z2 = ' '.join(f'{zs[0, k, j2].item():5.2f}' for k in range(K))
    bmax = ' '.join(f'{zs[0, k].max().item():5.2f}' for k in range(K))
    print(f'{i}   {int(y[i])}    {r:5.0f} | {z1} | {z2} | {bmax}')
