"""Iteration-2 probe #2: line identification.
(a) z near 3 x BPFI in the fault window (is the 3rd harmonic present?),
(b) confirm the healthy 3000-6000 Hz band-max line sits at 4 x shaft,
(c) window/tolerance geometry at other rpm (do template windows ever swallow the
    1x/2x/4x shaft healthy lines?).  Analysis only."""
import numpy as np
import torch
import torch.nn as nn
import t2w_base as tb
import iter1

d = np.load('cases.npz')
X = torch.tensor(d['X'].astype('float32'))
y, rpm = d['y'], d['rpm']
o = tb.fault_orders()

def feats(net, x):
    with torch.no_grad():
        z = torch.relu(net.fb(x))
        e = net.pool(net.absum(z))
        zf = torch.relu(net.fourier(e))
        B_, K, _ = zf.shape
        m = nn.functional.max_pool1d(zf.view(B_ * K, 1, -1), tb.NPH, tb.NPH).view(B_, K, net.F)
        return net.norm(m)

# (a) 3 x BPFI neighbourhood in the fault window
r = float(rpm[0]); fr = r / 60.0
net = iter1.Net(r).eval()
zs = feats(net, X[0:1].unsqueeze(1))[0].numpy()
f3 = 3 * o['bpfi'] * fr
print(f'(a) fault window, rpm={r}: 3x BPFI = {f3:.2f} Hz')
for k in range(3):
    lo, hi = tb.BANDS[k]
    seg = [(int(f), float(zs[k, int(np.argmin(np.abs(tb.FGRID - f)))])) for f in np.arange(f3 - 6, f3 + 7, 2)]
    print(f'    band {lo}-{hi} Hz: ' + ' '.join(f'{f}:{v:+.2f}' for f, v in seg))

# (b) healthy 3000-6000 Hz line: dump bins 105..125 and compare with 4x fr
print('(b) healthy windows, 3000-6000 Hz band, bins 105..125 Hz:')
for i in [1, 2, 3, 4, 5]:
    r = float(rpm[i]); fr = r / 60.0
    net = iter1.Net(r).eval()
    zs = feats(net, X[i:i + 1].unsqueeze(1))[0, 1].numpy()
    seg = ' '.join(f'{int(f)}:{zs[int(np.argmin(np.abs(tb.FGRID - f)))]:+.2f}' for f in np.arange(108, 124, 2))
    print(f'    win {i} rpm={r:.0f} 4xfr={4*fr:.2f} Hz | {seg}')

# (c) spacing between 4x shaft (strongest healthy line) and every template line,
#     vs the half-width of the template windows, over a range of rpm
print('(c) 4x-shaft line vs template windows (half-widths), rpm in [300 .. 3000]:')
tpl = {'1BPFI': o['bpfi'], '2BPFI': 2 * o['bpfi'], '2BSF': 2 * o['bsf'], '4BSF': 4 * o['bsf'],
       '1BSF': o['bsf'], '1BPFO': o['bpfo'], '2BPFO': 2 * o['bpfo']}
worst = {}
for rpm_ in [300, 600, 1000, 1500, 1730, 2000, 2500, 3000]:
    fr_ = rpm_ / 60.0
    row = []
    for nm, mult in tpl.items():
        f_line = 4 * fr_
        f0 = mult * fr_
        hw = 0.01 * f0 + 1.0          # same tolerance formula as the networks
        gap = abs(f_line - f0) - hw   # margin of the 4xfr line outside the window
        row.append(f'{nm}:{gap:+6.2f}')
        worst[nm] = min(worst.get(nm, 1e9), gap)
    print(f'    rpm={rpm_:5d}: ' + ' '.join(row))
print('    worst gap over that rpm range:', {k: f'{v:.2f} Hz' for k, v in worst.items()})
