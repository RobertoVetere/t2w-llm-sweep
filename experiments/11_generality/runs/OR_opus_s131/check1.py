import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet
d = np.load('cases.npz'); X, y, rpm = d['X'], d['y'], d['rpm']
for i in range(len(y)):
    x = torch.tensor(X[i:i+1, None, :])
    o = Net(float(rpm[i]))(x)[0]; o1 = HandNet(float(rpm[i]))(x)[0]
    print(i, y[i], rpm[i], np.round(o.numpy(), 2), int(o.argmax()), '| v1 IR/B same:', torch.allclose(o[:3], o1[:3], atol=1e-4))
