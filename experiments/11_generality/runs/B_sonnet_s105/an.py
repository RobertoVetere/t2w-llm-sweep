import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=fault_orders(); print(y,rpm,o)
net=HandNet(1730)
# envelope spectrum z-scores per band, print top peaks
def env(x,rp):
    n=HandNet(float(rp))
    xt=torch.tensor(x)[None,None]
    with torch.no_grad():
        e=n.pool(n.absum(torch.relu(n.fb(xt))))
        z=torch.relu(n.fourier(e)); B,K,_=z.shape
        m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,n.F)
        return n.norm(m)[0].numpy()
for i in range(6):
    fr=rpm[i]/60; zs=env(X[i],rpm[i])
    print('win',i,y[i],'fr',fr)
    for k in range(5):
        idx=np.argsort(-zs[k])[:4]
        print(' band',k,[(FGRID[j],round(float(zs[k][j]),1),round(FGRID[j]/fr,2)) for j in idx])
print('---- FTF harmonics z (max over bands)')
for i in range(6):
    fr=rpm[i]/60; zs=env(X[i],rpm[i]); r=[]
    for h in (1,2,3,4):
        f0=h*o['ftf']*fr; idx=np.where(abs(FGRID-f0)<=0.01*f0+1)[0]
        r.append(round(float(zs[:,idx].max()),1))
    print(i,y[i],r, [round(float(zs[:,np.where(abs(FGRID-h*o['ftf']*fr)<=0.01*h*o['ftf']*fr+1)[0]].max(1)[k]),1) for h in (1,2,3) for k in (0,1)])
