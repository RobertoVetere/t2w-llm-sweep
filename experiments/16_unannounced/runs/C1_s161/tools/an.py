import sys; sys.path.insert(0,'/tmp/wsp16/C1_s161')
import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(6):
    net=HandNet(R[i]); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yv=torch.relu(net.fb(x)); e=net.pool(net.absum(yv)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(5,-1); zs=net.norm(m).numpy()
    fr=R[i]/60
    print(i,y[i],R[i], 'rms',X[i].std(), 'kurt', ((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    for k in range(2):
        top=np.argsort(zs[k])[::-1][:12]
        print('  band',k,[(FGRID[t], round(FGRID[t]/fr,2), round(float(zs[k][t]),1)) for t in top])
    def at(f,k):
        idx=np.where(np.abs(FGRID-f)<=0.01*f+1)[0]; return round(float(zs[k][idx].max()),1) if len(idx) else None
    for name,mult in [('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('3bpfi',3*o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('2bpfi-1',2*o['bpfi']-1),('2bpfi+1',2*o['bpfi']+1),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('3bpfo',3*o['bpfo']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf'])]:
        print('   ',name,[at(mult*fr,k) for k in range(3)])
