import sys; sys.path.insert(0,'/tmp/wsp18/C1_s202')
import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('/tmp/wsp18/C1_s202/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(6):
    net=HandNet(R[i]); fr=R[i]/60
    x=torch.tensor(X[i]).view(1,1,-1)
    yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
    m=nn.functional.max_pool1d(z.view(net.K,1,-1),NPH,NPH).view(net.K,net.F); zs=net.norm(m).numpy()
    print('win',i,'y',y[i],'rms',X[i].std())
    tg={'ftf':o['ftf'],'bsf-ftf':o['bsf']-o['ftf'],'bsf':o['bsf'],'bsf+ftf':o['bsf']+o['ftf'],'2bsf-ftf':2*o['bsf']-o['ftf'],'2bsf':2*o['bsf'],'2bsf+ftf':2*o['bsf']+o['ftf'],'3bsf':3*o['bsf'],'4bsf':4*o['bsf'],'2ftf':2*o['ftf'],'bpfo':o['bpfo'],'bpfi':o['bpfi'],'1x':1}
    for k in range(3):
        s=[]
        for n,mu in tg.items():
            f0=mu*fr; idx=np.where(np.abs(FGRID-f0)<=0.01*f0+1)[0]; s.append(f'{n}:{zs[k,idx].max():.1f}')
        top=np.argsort(zs[k])[::-1][:6]
        print(' band',k,' '.join(s)); print('   top',[(FGRID[t],round(zs[k,t],1),round(FGRID[t]/fr,3)) for t in top])
