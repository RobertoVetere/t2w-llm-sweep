import numpy as np, torch, iter1, t2w_base as t
d=np.load('cases.npz')
for i in range(6):
    n=iter1.Net(int(d['rpm'][i])); b=t.HandNet(int(d['rpm'][i]))
    x=torch.tensor(d['X'][i:i+1,None])
    print(i,d['y'][i],n(x).detach().numpy().round(2), b(x).detach().numpy().round(2))
# synthetic sanity: noise at other rpms
for r in (1730,1797):
    n=iter1.Net(r); x=torch.randn(20,1,24000)*0.06
    print(r,n(x).max(0).values.detach().numpy().round(2))
