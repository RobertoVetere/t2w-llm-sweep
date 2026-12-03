import numpy as np, torch, iter1
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for r in (200,500,1000,2000):
    n=iter1.Net(r); print(r, n.kept)
net=iter1.Net(500)
with torch.no_grad():
    out=net(torch.tensor(X))
for i in range(6): print(i,y[i],out[i].numpy().round(2), out[i].argmax().item())
