# Analysis (separate from iter1.py): replicate v1's envelope-spectrum front end
# and inspect the z-scored envelope at all candidate fault frequencies for the 6 cases.
import numpy as np, torch
import t2w_base as tb

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
print('y =', y, '  rpm =', rpm)
print('fault orders:', tb.fault_orders())

orders = tb.fault_orders()
fqs = {
    'BPFO': orders['bpfo'], '2BPFO': 2 * orders['bpfo'], '3BPFO': 3 * orders['bpfo'],
    'BPFI': orders['bpfi'], 'BPFI-1': orders['bpfi'] - 1, 'BPFI+1': orders['bpfi'] + 1,
    '2BPFI': 2 * orders['bpfi'], '3BPFI': 3 * orders['bpfi'],
    'BSF': orders['bsf'], '2BSF': 2 * orders['bsf'], '4BSF': 4 * orders['bsf'],
    'FTF': orders['ftf'], '1x': 1.0, '2x': 2.0, '3x': 3.0,
}

for i in range(len(X)):
    net = tb.HandNet(float(rpm[i]))
    store = {}
    def hook(m, inp, out):
        store['zs'] = out.detach().cpu().numpy()
    h = net.norm.register_forward_hook(hook)
    with torch.no_grad():
        logits, scores = net.forward(torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1),
                                     return_scores=True)
    h.remove()
    zs = store['zs'][0]                      # (K, F)
    fr = rpm[i] / 60.0
    row = []
    for name, o in fqs.items():
        f = o * fr
        idx = np.where(np.abs(tb.FGRID - f) <= 0.01 * f + 1.0)[0]
        row.append(f'{name}[{f:7.1f}Hz]={"n/a" if len(idx)==0 else f"{zs[:, idx].max():6.2f}"}')
    mx = []
    for k in range(zs.shape[0]):
        j = int(zs[k].argmax())
        mx.append(f'b{k}@{tb.FGRID[j]:.0f}Hz z={zs[k, j]:.2f}')
    print(f'\ncase {i} y={y[i]} rpm={rpm[i]}  v1 logits={np.round(logits[0], 2)}  scores(IR,B)={np.round(scores[0], 2)}')
    print('  ', ' '.join(row[:8]))
    print('  ', ' '.join(row[8:]))
    print('   max-z bin per band:', ' '.join(mx))
