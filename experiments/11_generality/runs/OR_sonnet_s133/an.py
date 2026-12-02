import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X=d['X']; rpm=d['rpm']; print(d['y'],rpm)
for i in range(6):
    net=HandNet(rpm[i]); x=torch.tensor(X[i])[None,None]
    with torch.no_grad():
        y=torch.relu(net.fb(x)); e=net.pool(net.absum(y)); z=torch.relu(net.fourier(e))
        B,K,_=z.shape; m=torch.nn.functional.max_pool1d(z.view(K,1,-1),NPH,NPH).view(K,-1)
        zs=net.norm(m)[:, :]
    o=fault_orders(); fr=rpm[i]/60
    out=[]
    for k in range(K):
        r=[]
        for mult in [o['bpfo'],2*o['bpfo'],3*o['bpfo'],1,2]:
            f=mult*fr; idx=np.where(abs(FGRID-f)<=0.01*f+1)[0]; r.append(round(float(zs[k,idx].max()),1))
        out.append(r)
    print(i,out)
