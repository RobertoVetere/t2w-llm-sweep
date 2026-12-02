import sys; sys.path.insert(0,'.')
import numpy as np, torch
from t2w_base import HandNet, fault_orders
d=np.load('cases.npz'); X=torch.tensor(d['X'][:,None,:]); y=d['y']; rpm=d['rpm']
for i in range(6):
    n=HandNet(float(rpm[i]))
    a=n.absum(torch.relu(n.fb(X[i:i+1])))[0,:4]  # (4,T)
    T=a.shape[-1]
    for NS in (4,8):
        seg=a[:, :T//NS*NS].reshape(4,NS,-1)
        k=(seg**4).mean(-1)/((seg**2).mean(-1)**2)
        print(i,y[i],rpm[i],NS,'per-band min over subwin',k.min(1).values.numpy().round(1),'median',k.median(1).values.numpy().round(1))
    # count of impacts: peaks > 4*rms in band 0
    s=a[0]; r=s.pow(2).mean().sqrt()
    pk=(s>5*r).float().numpy()
    on=np.flatnonzero(np.diff(pk)>0); 
    print('   bursts >5rms band0:',len(on), 'gap median samples', np.median(np.diff(on)) if len(on)>2 else None)
