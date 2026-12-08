import numpy as np, torch, iter1, t2w_base as tb
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i]).view(1,1,-1)
    o,s=iter1.Net(float(R[i]))(x,True); o0=tb.HandNet(float(R[i]))(x)
    print(i,y[i],int(o.argmax()),np.round(o.numpy(),2),'v1',np.round(o0.detach().numpy(),2))
for r in (1730,1750,1772,1797,1500,3000): print(r, iter1.Net(r).nh)
