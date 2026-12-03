import numpy as np, torch, t2w_base as T
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=T.Net(500)
for s in (1,1e3):
  print(s, np.round(net(X*s).numpy(),2))
