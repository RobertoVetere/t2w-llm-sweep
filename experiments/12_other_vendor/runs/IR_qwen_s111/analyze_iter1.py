"""Analysis tool (separate from iter1.py): replicate v1's exact feature pipeline on the
6 cases and inspect the envelope-spectrum z-scores at bearing-fault orders and sidebands.
This is only for reasoning; nothing here is copied into the network weights."""
import numpy as np
import torch
import torch.nn as nn
import t2w_base as tb

d = np.load('cases.npz')
X = torch.tensor(d['X'].astype('float32'))[:, None, :]
y, rpm = d['y'], d['rpm']
o = tb.fault_orders()
print('orders:', {k: round(v, 4) for k, v in o.items()})

REFS = [('1x', 1.0), ('2x', 2.0), ('FTF', o['ftf']), ('BSF', o['bsf']), ('2BSF', 2 * o['bsf']),
        ('4BSF', 4 * o['bsf']), ('BPFO', o['bpfo']), ('2BPFO', 2 * o['bpfo']),
        ('BPFI', o['bpfi']), ('2BPFI', 2 * o['bpfi']),
        ('BPFI-1x', o['bpfi'] - 1.0), ('BPFI+1x', o['bpfi'] + 1.0),
        ('2BPFI-1x', 2 * o['bpfi'] - 1.0), ('2BPFI+1x', 2 * o['bpfi'] + 1.0)]

for i in range(len(y)):
    r = float(rpm[i])
    net = tb.HandNet(r)          # v1: reuses its exact modules -> identical features
    net.eval()
    x = X[i:i + 1]
    with torch.no_grad():
        z = torch.relu(net.fb(x))
        e = net.pool(net.absum(z))
        zf = torch.relu(net.fourier(e))
        B_, K, _ = zf.shape
        m = nn.functional.max_pool1d(zf.view(B_ * K, 1, -1), tb.NPH, tb.NPH).view(B_, K, net.F)
        zs = net.norm(m)                     # (1, K, F) z-scores
        out, sc = net(x, return_scores=True)
    print(f'--- window {i}: true={y[i]}  rpm={r}  fr={r/60:.3f} Hz')
    for k in range(K):
        row = zs[0, k].numpy()
        cells = []
        for name, order in REFS:
            f = order * r / 60.0
            j = int(np.argmin(np.abs(tb.FGRID - f)))
            cells.append(f'{name}={row[j]:+6.2f}')
        lo, hi = tb.BANDS[k]
        print(f'  band {lo:>5}-{hi:<5} Hz  maxz={row.max():5.2f} | ' + '  '.join(cells))
    print(f'  v1 logits N/IR/B/OR = {np.round(out[0].numpy(), 3)}   scores [_,B,OR] = {np.round(sc[0].numpy(), 3)}')
