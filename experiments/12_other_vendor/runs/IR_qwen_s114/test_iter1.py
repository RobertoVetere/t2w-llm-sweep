"""Test (separate tool, allowed): run iter1.Net on the 6 cases + sanity checks."""
import numpy as np
import torch
import iter1, t2w_base as T

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
CLS = T.CLASSES

preds = []
for i in range(len(X)):
    r = int(rpm[i])
    net = iter1.Net(r)
    net.eval()
    xt = torch.tensor(X[i], dtype=torch.float32).view(1, 1, -1)
    with torch.no_grad():
        out, sc = net.forward(xt, return_scores=True)
    pred = int(out.argmax(dim=1).item())
    preds.append(pred)
    tn, pn = CLS[int(y[i])], CLS[pred]
    mark = 'OK ' if pred == int(y[i]) else 'MISS'
    logits = np.round(out.numpy()[0], 2)
    scores = np.round(sc.numpy()[0], 2)
    print('win %d true=%-6s pred=%-6s %s logits N/IR/B/OR=%s sc IR/B/OR=%s'
          % (i, tn, pn, mark, logits, scores))

n_ok = sum(1 for p, t in zip(preds, y) if p == int(t))
print('\naccuracy on the 6 cases: %d/6 -> %s' % (n_ok, 'ALL OK' if n_ok == 6 else 'SOME MISS'))

# ---- sanity: healthy white noise at several speeds must not alarm (a priori)
rng = np.random.default_rng(0)
for r in [1000, 1730, 2500, 3300]:
    net = iter1.Net(r).eval()
    x = (rng.standard_normal((4, 1, T.WIN)) * 1e-4).astype(np.float32)
    with torch.no_grad():
        out = net.forward(torch.tensor(x))
    print('noise rpm=%d: logits=%s -> %s' % (r, np.round(out.numpy(), 2),
          [CLS[int(p)] for p in out.argmax(1).tolist()]))

# ---- sanity: construction at extreme speeds (components off-grid handled)
for r in [120, 60, 4000]:
    net = iter1.Net(r).eval()
    with torch.no_grad():
        out = net.forward(torch.tensor(np.zeros((1, 1, T.WIN), np.float32)))
    print('zero-signal rpm=%d: logits=%s (must be Normal)' % (r, np.round(out.numpy()[0], 2)))

# ---- forbidden token check on iter1.py
src = open('iter1.py').read()
banned = ['backward(', 'torch.optim', '.fit(', 'lstsq', 'linalg.solve', 'minimize',
          'curve_fit', 'sklearn', 'autograd', 'requires_grad=True', 'polyfit',
          'np.load', 'torch.load', 'open(', 'cases.npz', 'pickle']
hits = [b for b in banned if b in src]
print('forbidden tokens found in iter1.py:', hits if hits else 'NONE')

print('orders used:', T.fault_orders())
