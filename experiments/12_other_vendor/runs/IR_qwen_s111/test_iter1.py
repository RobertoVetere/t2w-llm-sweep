"""Verification for iter1.Net on the 6 cases (analysis/verification tool only)."""
import numpy as np
import torch
import t2w_base as tb
import iter1

# ---- 0) rule check: forbidden substrings in iter1.py ----
src = open('iter1.py').read()
for bad in ['backward(', 'torch.optim', '.fit(', 'lstsq', 'linalg.solve', 'minimize',
            'curve_fit', 'sklearn', 'autograd', 'requires_grad=True', 'polyfit',
            'np.load', 'torch.load', 'open(', 'cases.npz', 'pickle']:
    assert bad not in src, f'iter1.py contains forbidden substring {bad!r}'
print('rule check on iter1.py: OK')

# ---- 1) run both networks on the 6 cases ----
d = np.load('cases.npz')
X = torch.tensor(d['X'].astype('float32'))          # (6, 24000)
y, rpm = d['y'], d['rpm']
cls = ['Normal', 'IR', 'B', 'OR']

old, new = [], []
for i in range(len(y)):
    r = float(rpm[i])
    v1 = tb.HandNet(r).eval()
    net = iter1.Net(r).eval()
    x = X[i:i + 1].unsqueeze(1)                     # (1, 1, 24000)
    with torch.no_grad():
        out1, sc1 = v1(x, return_scores=True)
        out2, sc2 = net(x, return_scores=True)
    o1, o2 = out1[0].numpy(), out2[0].numpy()
    old.append(o1); new.append(o2)
    p1, p2 = cls[int(o1.argmax())], cls[int(o2.argmax())]
    mark = '   <-- FIXED' if p1 != p2 else ''
    print(f'win {i} true={cls[int(y[i])]:<7} rpm={r:5.0f}  '
          f'v1 {o1.round(2)} -> {p1:<7} | iter1 {o2.round(2)} -> {p2:<7}{mark}')
    # B and OR logits must be identical to v1 (preserved by construction)
    assert np.allclose(o1[2:4], o2[2:4], atol=0), 'B/OR logit changed vs v1!'
    assert np.allclose(o1[0], o2[0]), 'Normal logit changed vs v1!'
old, new = np.array(old), np.array(new)
print('B/OR and Normal logits identical to v1 for all 6 windows: OK')

# ---- 2) accuracy on these cases ----
pred = new.argmax(axis=1)
print(f'accuracy on the 6 cases: {(pred == y).sum()}/6   per-window correct: {(pred == y).tolist()}')

# ---- 3) batched forward (grader-style): B=6, all one net at a single rpm ----
with torch.no_grad():
    xb = X.unsqueeze(1)                             # (6, 1, 24000)
    net_b = iter1.Net(1740.0).eval()
    ob = net_b(xb)
assert ob.shape == (6, 4), ob.shape
print('batched forward shape OK:', tuple(ob.shape))
pred_b = [cls[int(v)] for v in ob.argmax(axis=1).numpy()]
print('single-net (rpm=1740) batched preds:', pred_b)

# ---- 4) IR logit is no longer constant; speed-adaptive bin selection ----
with torch.no_grad():
    a = iter1.Net(1730.0)(X[0:1].unsqueeze(1))[0, 1].item()
    b = iter1.Net(1800.0)(X[0:1].unsqueeze(1))[0, 1].item()
print(f'IR logit of the fault window at 1730 vs 1800 rpm: {a:.3f} vs {b:.3f}')
