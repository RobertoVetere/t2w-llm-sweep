"""Iteration-2 probe: replicate iter1's exact pipeline and dump the per-band, per-harmonic
slot maxima (the raw quantities the IR/B/OR scores are built from), for all 6 cases.
Analysis only; nothing here enters the network weights."""
import numpy as np
import torch
import torch.nn as nn
import t2w_base as tb
import iter1

d = np.load('cases.npz')
X = torch.tensor(d['X'].astype('float32'))
y, rpm = d['y'], d['rpm']
o = tb.fault_orders()

for i in range(len(y)):
    r = float(rpm[i])
    net = iter1.Net(r).eval()
    x = X[i:i + 1].unsqueeze(1)
    with torch.no_grad():
        out, sc = net(x, return_scores=True)
        z = torch.relu(net.fb(x))
        e = net.pool(net.absum(z))
        zf = torch.relu(net.fourier(e))
        B_, K, _ = zf.shape
        m = nn.functional.max_pool1d(zf.view(B_ * K, 1, -1), tb.NPH, tb.NPH).view(B_, K, net.F)
        zs = net.norm(m)                       # (1, K, F)
        g = net.gather(zs).view(B_ * K, 1, -1)
        g = net.slotmax(g).view(B_, K, net.nh)  # (1, K, 6) per-band per-harmonic max-z
    g = g[0].numpy()
    names = ['1BPFI', '2BPFI', '2BSF', '4BSF', '1BSF', '1BPFO', '2BPFO']
    # slots order: IR(1BPFI,2BPFI), B(2BSF,4BSF,1BSF), OR(1BPFO,2BPFO)
    row = ' | '.join(f'{nm}=' + '/'.join(f'{g[k, s]:5.2f}' for k in range(K)) for s, nm in enumerate(names))
    print(f'win {i} true={int(y[i])} rpm={r:5.0f}  IR={sc[0,0]:5.2f} B={sc[0,1]:5.2f} OR={sc[0,2]:5.2f}  logits={np.round(out[0].numpy(),2)}')
    print('   band0/1/2/3/4 max-z per harmonic: ' + row)

# also: where are the 3000-6000 Hz healthy band-max lines (freq of the max-z bin)?
print()
print('healthy windows: frequency of the max-z bin in each band')
for i in range(len(y)):
    if y[i] != 0:
        continue
    r = float(rpm[i])
    net = iter1.Net(r).eval()
    x = X[i:i + 1].unsqueeze(1)
    with torch.no_grad():
        z = torch.relu(net.fb(x))
        e = net.pool(net.absum(z))
        zf = torch.relu(net.fourier(e))
        B_, K, _ = zf.shape
        m = nn.functional.max_pool1d(zf.view(B_ * K, 1, -1), tb.NPH, tb.NPH).view(B_, K, net.F)
        zs = net.norm(m)
    row = []
    for k in range(K):
        v = zs[0, k].numpy()
        j = int(np.argmax(v))
        row.append(f'{tb.BANDS[k][0]}-{tb.BANDS[k][1]}Hz:{tb.FGRID[j]:.0f}Hz(z{v[j]:.2f})')
    print(f'  win {i}: ' + '  '.join(row))
