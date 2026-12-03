import io, torch
import numpy as np
import t2w_base as tb
from iter1 import Net, CLASSES

# 1) forbidden substrings
src = io.open('iter1.py', encoding='utf-8').read()
banned = ['backward(', 'torch.optim', '.fit(', 'lstsq', 'linalg.solve', 'minimize',
          'curve_fit', 'sklearn', 'autograd', 'requires_grad=True', 'polyfit',
          'np.load', 'torch.load', 'open(', 'cases.npz', 'pickle']
print('forbidden substrings in iter1.py:', [b for b in banned if b in src] or 'NONE')

# 2) API contract: Net(rpm), forward((B,1,24000)) -> (B,4) logits, order N/IR/B/OR
net = Net(1730.0)
assert isinstance(net, torch.nn.Module)
with torch.no_grad():
    out = net.forward(torch.randn(2, 1, 24000))
print('API ok:', tuple(out.shape))

# 3) fault frequencies come from fault_orders() (no hard-coded orders)
import re
assert 'fault_orders' in src
for bad in ['3.585', '5.415', '2.357', '0.398', '103.4', '156.1']:
    assert bad not in src, f'hard-coded number {bad} found'
print('no hard-coded fault frequencies/orders')

# 4) cases: 6/6 and bit-identical Normal/IR/B vs v1
d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
corr, md = 0, 0.0
for i in range(len(X)):
    xt = torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        l1 = Net(float(rpm[i])).forward(xt)[0].numpy()
        lv = tb.HandNet(float(rpm[i])).forward(xt)[0].numpy()
    corr += int(l1.argmax() == y[i]); md = max(md, float(np.abs(l1[:3]-lv[:3]).max()))
print(f'cases: {corr}/6 correct; Normal/IR/B logits identical to v1 (max diff {md})')

# 5) geometry portability: change bearing geometry via a patched fault_orders? not needed -
# just confirm Net uses the imported function and builds across speeds
for r in [800, 1200, 1730, 2000, 2216, 2500, 4500]:
    Net(float(r))
print('builds across 800..4500 rpm OK')
