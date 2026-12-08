import numpy as np, torch, t2w_base as tb, iter1
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
for r in [1730,1750,1772,1797]: print(r, iter1.clean_templates(r/60))
for i in range(6):
    x=torch.tensor(X[i]).view(1,1,-1)
    a=iter1.Net(float(R[i]))(x)[0]; b=tb.HandNet(float(R[i]))(x)[0]
    print(i,y[i],a.argmax().item(),a.numpy().round(2),'v1 B',b[2].item())
