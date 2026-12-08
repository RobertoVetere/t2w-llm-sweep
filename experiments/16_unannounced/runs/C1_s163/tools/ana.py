import sys; sys.path.insert(0,'/tmp/wsp16/C1_s163')
import numpy as np, torch
from t2w_base import *
d=np.load('/tmp/wsp16/C1_s163/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(6):
    net=HandNet(R[i]); x=torch.tensor(X[i][None,None])
    with torch.no_grad():
        yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(5,-1); zs=net.norm(m).numpy()
    fr=R[i]/60
    print(i,y[i],R[i])
    for k in range(5):
        def at(f):
            idx=np.where(np.abs(FGRID-f)<=0.01*f+1)[0]; return zs[k,idx].max() if len(idx) else np.nan
        names=[('fr',fr),('2fr',2*fr),('BPFI',o['bpfi']*fr),('2BPFI',2*o['bpfi']*fr),('3BPFI',3*o['bpfi']*fr),('BPFI-fr',(o['bpfi']-1)*fr),('BPFI+fr',(o['bpfi']+1)*fr),('BPFO',o['bpfo']*fr),('2BPFO',2*o['bpfo']*fr),('BSF',o['bsf']*fr),('2BSF',2*o['bsf']*fr),('4BSF',4*o['bsf']*fr)]
        print('  band',k,' '.join(f'{n}={at(f):.1f}' for n,f in names), 'top', FGRID[np.argsort(zs[k])[-5:]])
