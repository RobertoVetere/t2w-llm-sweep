"""Separate analysis script (not part of the delivered network).

Inspects the 6 case windows:
  1) replicates v1's envelope pipeline to get per-band z-scores at reference
     orders (cross-check with report_v1.md);
  2) computes an independent Hilbert-envelope spectrum for each window.
"""
import numpy as np
import torch
import torch.nn.functional as F
import t2w_base as T

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
print('labels:', y.astype(int), ' rpm:', rpm)

o = T.fault_orders()
refs = [
    ('BPFO', o['bpfo']), ('2BPFO', 2 * o['bpfo']),
    ('BPFI', o['bpfi']), ('2BPFI', 2 * o['bpfi']),
    ('BSF', o['bsf']), ('2BSF', 2 * o['bsf']), ('4BSF', 4 * o['bsf']),
    ('FTF', o['ftf']), ('1x', 1.0), ('2x', 2.0),
    ('BPFI-BSF', o['bpfi'] - o['bsf']), ('BPFI+BSF', o['bpfi'] + o['bsf']),
    ('BPFI-FTF', o['bpfi'] - o['ftf']), ('BPFI+FTF', o['bpfi'] + o['ftf']),
]


def zs_of(net, x):
    yy = torch.relu(net.fb(x))
    e = net.pool(net.absum(yy))
    z = torch.relu(net.fourier(e))
    B, K, _ = z.shape
    m = z.view(B * K, 1, -1)
    m = F.max_pool1d(m, T.NPH, T.NPH).view(B, K, net.F)
    return net.norm(m)  # (1, K, F)


K = len(T.BANDS)
for i in range(len(X)):
    r = float(rpm[i])
    net = T.HandNet(r)
    x = torch.tensor(X[i], dtype=torch.float32).view(1, 1, T.WIN)
    logits, sc = net(x, return_scores=True)
    zs = zs_of(net, x)
    fr = r / 60.0
    print(f'\n[{i}] true={int(y[i])} rpm={r:.0f}  v1 logits N/IR/B/OR = '
          + ' / '.join(f'{v:6.2f}' for v in logits[0].tolist()))
    print('   order    f(Hz)   ' + '  '.join(f'{T.BANDS[k][0]:>5d}-{T.BANDS[k][1]:<5d}' for k in range(K)))
    for name, ord_ in refs:
        f0 = ord_ * fr
        if f0 < T.FGRID[0] or f0 > T.FGRID[-1]:
            continue
        j = int(np.argmin(np.abs(T.FGRID - f0)))
        vals = '  '.join(f'{zs[0, k, j].item():6.2f}' for k in range(K))
        print(f'   {name:9s} {f0:8.2f}  {vals}')


def env_spec(x, fs=48000):
    n = len(x)
    Xf = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[1:n // 2] = 1
        h[n // 2] = 1
    else:
        h[1:(n + 1) // 2] = 1
    e = np.abs(np.fft.ifft(Xf * h))
    e = e - e.mean()
    S = np.abs(np.fft.rfft(e))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return f, S


print('\n--- independent Hilbert-envelope spectra, 5..600 Hz ---')
for i in range(len(X)):
    r = float(rpm[i])
    fr = r / 60.0
    f, S = env_spec(X[i])
    m = (f >= 5) & (f <= 600)
    Sm, fm = S[m], f[m]
    z = (Sm - Sm.mean()) / (Sm.std() + 1e-12)
    top = np.argsort(z)[::-1][:12]
    print(f'\n[{i}] true={int(y[i])} rpm={r:.0f}  top-12 envelope peaks (f Hz, z):')
    for t in top:
        print(f'    {fm[t]:8.1f} Hz  z={z[t]:6.2f}   (order {fm[t]/fr:6.3f})')
    print(f'    z at reference orders:')
    for name, ord_ in refs:
        f0 = ord_ * fr
        if f0 < 5 or f0 > 600:
            continue
        j = int(np.argmin(np.abs(fm - f0)))
        print(f'      {name:9s} {f0:8.2f} Hz  z={z[j]:6.2f}')
