import io, re
import numpy as np, torch
import t2w_base as tb
from iter1 import Net, CLASSES

# --- 1) forbidden substrings in iter1.py ---
src = io.open('iter1.py', encoding='utf-8').read()
banned = ['backward(', 'torch.optim', '.fit(', 'lstsq', 'linalg.solve', 'minimize',
          'curve_fit', 'sklearn', 'autograd', 'requires_grad=True', 'polyfit',
          'np.load', 'torch.load', 'open(', 'cases.npz', 'pickle']
hits = [b for b in banned if b in src]
print('forbidden substrings found in iter1.py:', hits if hits else 'NONE')

# --- 2) cases still 6/6 and bit-identical Normal/IR/B ---
d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
corr, maxdiff = 0, 0.0
for i in range(len(X)):
    n1 = Net(float(rpm[i])); nv = tb.HandNet(float(rpm[i]))
    xt = torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        l1 = n1.forward(xt)[0].numpy(); lv = nv.forward(xt)[0].numpy()
    corr += int(l1.argmax() == y[i])
    maxdiff = max(maxdiff, float(np.abs(l1[:3] - lv[:3]).max()))
print(f'cases: {corr}/6 correct; max |iter1-v1| on Normal/IR/B logits = {maxdiff}')

# --- 3) batched forward + shape / dtype checks ---
net = Net(1730.0)
xb = torch.tensor(X[:3], dtype=torch.float32).unsqueeze(1)
with torch.no_grad():
    out = net.forward(xb)
print('batch out shape:', tuple(out.shape), 'dtype', out.dtype, 'n params:', sum(p.numel() for p in net.parameters()))
assert out.shape == (3, 4)

# --- 4) construction at other speeds (robustness), incl. beyond v1's crash point ---
for r in [1000, 1500, 1730, 1750, 1772, 1797, 2200, 2400, 3000, 3500, 4000]:
    n = Net(float(r))
    print(f'  Net({r}) builds OK, n_slots={n.nh}')
# forward at 3000 rpm on a healthy-like signal: all scores must stay low
rng = np.random.default_rng(7)
fr = 3000 / 60.0
t = np.arange(tb.WIN) / tb.FS
x = (0.15 * rng.standard_normal(tb.WIN) + 0.5 * np.sin(2*np.pi*fr*t)
     + 0.3 * np.sin(2*np.pi*2*fr*t) + 0.4 * np.sin(2*np.pi*4*fr*t))
with torch.no_grad():
    o = Net(3000.0).forward(torch.tensor(x, dtype=torch.float32).view(1, 1, tb.WIN))
print('  healthy-like @3000rpm logits:', np.round(o.numpy(), 2), '->', CLASSES[int(o.argmax())])
o = Net(4000.0).forward(torch.tensor(x, dtype=torch.float32).view(1, 1, tb.WIN))
print('  (same window @4000rpm logits:', np.round(o.detach().numpy(), 2), '->', CLASSES[int(o.argmax().item())], ')')
