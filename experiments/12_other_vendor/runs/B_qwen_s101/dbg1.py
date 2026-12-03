import numpy as np, torch
from t2w_base import HandNet

X = np.load("cases.npz")["X"]
x = torch.tensor(X[0][None, None, :], dtype=torch.float32)
print("x shape:", x.shape)
net = HandNet(1730)
with torch.no_grad():
    yv = torch.relu(net.fb(x))
    print("after fb:", yv.shape)
    e = net.pool(net.absum(yv))
    print("after pool:", e.shape)
    z = torch.relu(net.fourier(e))
    print("after fourier:", z.shape)
