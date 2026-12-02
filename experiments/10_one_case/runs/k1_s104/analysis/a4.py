import sys; sys.path.insert(0,'.')
import numpy as np, torch
from t2w_base import HandNet, fault_orders, FS
d=np.load('cases.npz'); X=torch.tensor(d['X'][:,None,:]); y=d['y']; rpm=d['rpm']
for i in [0,1]:
    n=HandNet(float(rpm[i]))
    a=n.absum(torch.relu(n.fb(X[i:i+1])))[0,:4].numpy()
    seg=a[:, :47*500].reshape(4,47,500)  # 48 segments of ~10ms
    r=np.sqrt((seg**2).mean(-1)); 
    np.set_printoptions(linewidth=250)
    print(i,'rms per 10ms band0', (r[0]/np.median(r[0])).round(1))
    print(i,'rms per 10ms band1', (r[1]/np.median(r[1])).round(1))
    s=a[0]; thr=8*np.sqrt(np.median(s**2))
    idx=np.flatnonzero(s>thr)
    if len(idx):
        ev=[idx[0]]+[j for p,j in zip(idx[:-1],idx[1:]) if j-p>100]
        print(' events (ms):',(np.array(ev)/FS*1000).round(1))
        print(' gaps (ms):',np.diff(np.array(ev)/FS*1000).round(1))
fr=1750/60; o=fault_orders()
print('periods ms: shaft',1000/fr,'BSF',1000/(o['bsf']*fr),'2BSF',1000/(2*o['bsf']*fr),'FTF',1000/(o['ftf']*fr),'BPFO',1000/(o['bpfo']*fr),'BPFI',1000/(o['bpfi']*fr))
