import numpy as np, torch, t2w_base as tb, iter1
d=np.load('cases.npz')
for x,y,r in zip(d['X'],d['y'],d['rpm']):
    xx=torch.tensor(x).view(1,1,-1)
    o,s=iter1.Net(int(r))(xx,return_scores=True); o1=tb.HandNet(int(r))(xx)
    print(y,r,o.numpy().round(2),'v1',o1.numpy().round(2))
for r in (1730,1750,1772,1797): iter1.Net(r)
