import numpy as np, torch
import t2w_base as tb, iter1
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i][None,None])
    o,_=iter1.Net(float(rpm[i]))(x,return_scores=True)
    o0=tb.HandNet(float(rpm[i]))(x)
    print(i,y[i],int(o.argmax()),np.round(o[0].numpy(),2),'v1 B',round(float(o0[0,2]),3))
# B-template equivalence on synthetic noise at other speeds
for r in (1730,1772,1797):
    x=torch.randn(2,1,24000)
    print(r, torch.allclose(iter1.Net(r)(x)[:,2], tb.HandNet(r)(x)[:,2], atol=1e-5))
