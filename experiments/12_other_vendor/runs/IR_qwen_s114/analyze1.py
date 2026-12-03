"""Analysis (separate tool, allowed): inspect the 6 cases with v1's front-end to
understand what an IR detector should look at. No network is modified here."""
import numpy as np
import torch
import torch.nn.functional as F
import t2w_base as T

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
o = T.fault_orders()
print('fault orders:', o)

def fqs_of(fr):
    return {
        'bpfo': o['bpfo'], '2bpfo': 2*o['bpfo'], 'bpfi': o['bpfi'],
        '2bpfi': 2*o['bpfi'], '3bpfi': 3*o['bpfi'],
        'bsf': o['bsf'], '2bsf': 2*o['bsf'], '4bsf': 4*o['bsf'],
        'ftf': o['ftf'], '2ftf': 2*o['ftf'],
        'fr': 1.0, '2fr': 2.0, '3fr': 3.0, '4fr': 4.0,
        'bpfi-ftf': o['bpfi']-o['ftf'], 'bpfi+ftf': o['bpfi']+o['ftf'],
        'bpfo-ftf': o['bpfo']-o['ftf'], 'bpfo+ftf': o['bpfo']+o['ftf'],
        'bpfi-bsf': o['bpfi']-o['bsf'], 'bpfi+bsf': o['bpfi']+o['bsf'],
        'bsf+bpfo': o['bsf']+o['bpfo'], 'bsf-bpfo': o['bsf']-o['bpfo'],
    }

def get_zs(net, x):
    """Reproduce v1 internals up to the per-band z-scored envelope spectrum (B,K,F)."""
    y1 = torch.relu(net.fb(x))
    e = net.pool(net.absum(y1))
    z = torch.relu(net.fourier(e))
    B, K, _ = z.shape
    m = z.view(B*K, 1, -1)
    m = F.max_pool1d(m, T.NPH, T.NPH).view(B, K, net.F)
    return net.norm(m)

ztab = {}
for i in range(len(X)):
    r = int(rpm[i])
    net = T.HandNet(r)
    net.eval()
    fr = r / 60.0
    xt = torch.tensor(X[i], dtype=torch.float32).view(1, 1, -1)
    with torch.no_grad():
        out, sc = net.forward(xt, return_scores=True)
        zs = get_zs(net, xt)[0].numpy()          # (K, F)
    fq = fqs_of(fr)
    print(f'\n=== window {i} true={int(y[i])} rpm={r} fr={fr:.2f} Hz  logits N/IR/B/OR = '
          f'{np.round(out.numpy()[0], 2)}  sc(B,OR)={np.round(sc.numpy()[0], 2)}')
    for k, (lo, hi) in enumerate(T.BANDS):
        band = zs[k]
        top = np.argsort(band)[::-1][:10]
        print(f'  band {lo}-{hi:>5}: ' +
              '  '.join(f'{T.FGRID[j]:.0f}Hz:{band[j]:+.1f}' for j in top))
    line = {}
    for nm, ordv in fq.items():
        f0 = ordv * fr
        idx = np.where(np.abs(T.FGRID - f0) <= 0.01 * f0 + 1.0)[0]
        line[nm] = float(band_max) if False else (float(zs[:, idx].max()) if len(idx) else np.nan)
    ztab[i] = line
    print('  z(max in tol window, over bands): ' +
          '  '.join(f'{k}={v:+.1f}' for k, v in line.items() if not np.isnan(v)))

print('\nSummary table (rows=windows):')
hdr = list(fqs_of(1730/60.0).keys())
print('win | true | ' + ' | '.join(f'{h:>9}' for h in hdr))
for i in range(len(X)):
    row = ztab[i]
    print(f'{i} | {int(y[i]):>4} | ' + ' | '.join(f'{row[h]:+9.1f}' for h in hdr))
