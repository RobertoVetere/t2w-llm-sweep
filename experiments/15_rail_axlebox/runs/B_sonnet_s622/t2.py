import numpy as np, torch, sys, iter1, iter2
d=np.load('cases.npz'); X=d['X'];rpm=d['rpm']
for i in range(6):
    a=iter1.Net(int(rpm[i])).eval(); b=iter2.Net(int(rpm[i])).eval()
    with torch.no_grad(): print(i,d['y'][i],a(torch.tensor(X[i:i+1])).numpy().round(2),b(torch.tensor(X[i:i+1])).numpy().round(2))
x=torch.tensor(X[:2])
for r in (200,1000,1500,2000):
    n=iter2.Net(r).eval()
    with torch.no_grad(): print(r,n.v1.pool.kernel_size,n.v1.F,n(x).numpy().round(2).tolist())
