import sys; sys.path.insert(0, '/tmp/wsp16/C0_s189')
import numpy as np, torch
from t2w_base import HandNet
from iter1 import Net
d = np.load('/tmp/wsp16/C0_s189/cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
for i in range(len(y)):
    x = torch.tensor(X[i:i+1, None])
    o1 = HandNet(int(rpm[i]))(x)[0].numpy(); o2, sc = Net(int(rpm[i]))(x, True)
    print(i, y[i], rpm[i], np.round(o1, 2), np.round(o2[0].numpy(), 2), int(o2.argmax()))
# B behaviour preserved on random synthetic input too
x = torch.randn(3, 1, 24000)
print('B diff', (HandNet(1750)(x)[:, 2] - Net(1750)(x)[:, 2]).abs().max().item())
