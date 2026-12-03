"""Final grader-style check."""
import importlib, sys
for m in list(sys.modules):
    if m in ('iter1', 't2w_base'):
        del sys.modules[m]
import numpy as np, torch
import iter1
importlib.reload(iter1)

# interface: Net(rpm), forward((B,1,24000)) -> (B,4), order Normal, IR, B, OR
x = torch.randn(2, 1, 24000)
net = iter1.Net(1730)
assert isinstance(net, torch.nn.Module)
out = net(x)
assert out.shape == (2, 4), out.shape
# float rpm also fine
out2 = iter1.Net(1750.0)(torch.randn(1, 1, 24000))
assert out2.shape == (1, 4)

# on the real cases
d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
preds = []
for i in range(len(X)):
    xi = torch.tensor(X[i].astype(np.float32)).view(1, 1, -1)
    preds.append(int(iter1.Net(float(rpm[i]))(xi).argmax()))
print('predictions:', preds, ' true:', [int(t) for t in y])
assert preds == [int(t) for t in y], 'MISMATCH'

# fault frequencies come from t2w_base.fault_orders()
import inspect
src = inspect.getsource(iter1)
assert 'from t2w_base import' in src and 'fault_orders' in src
assert '3.585' not in src and '5.415' not in src and '2.357' not in src  # no hard-coded orders

# forbidden tokens
banned = ['backward(', 'torch.optim', '.fit(', 'lstsq', 'linalg.solve', 'minimize',
          'curve_fit', 'sklearn', 'autograd', 'requires_grad=True', 'polyfit',
          'np.load', 'torch.load', 'open(', 'cases.npz', 'pickle']
hits = [b for b in banned if b in src]
print('forbidden tokens:', hits if hits else 'NONE')
assert not hits
print('ALL FINAL CHECKS PASSED')
