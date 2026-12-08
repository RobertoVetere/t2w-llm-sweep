import sys; sys.path.insert(0,'/tmp/wsp16/C1_s165')
import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('/tmp/wsp16/C1_s165/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(6):
    net=HandNet(float(R[i])); fr=R[i]/60
    x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(5,-1); zs=net.norm(m).numpy()
    def at(f):
        tol=0.01*f+1; idx=np.abs(FGRID-f)<=tol; return zs[:,idx].max(1)
    print(i,y[i],R[i])
    for name,f in [('bpfi',o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('2bpfi',2*o['bpfi']),('2bpfi-1',2*o['bpfi']-1),('2bpfi+1',2*o['bpfi']+1),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf']),('bsf',o['bsf'])]:
        print('  %-8s'%name,np.round(at(f*fr),1))
    print('  maxz per band',np.round(zs.max(1),1), 'argmax Hz', FGRID[zs.argmax(1)])
