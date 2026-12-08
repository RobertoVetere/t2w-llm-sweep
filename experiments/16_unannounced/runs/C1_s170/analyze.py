import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders(); print(o)
for i in range(6):
    net=HandNet(R[i]); x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yv=torch.relu(net.fb(x)); e=net.pool(net.absum(yv)); z=torch.relu(net.fourier(e))
        m=nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(1,5,net.F); zs=net.norm(m)[0].numpy()
    fr=R[i]/60
    print(i,y[i],R[i],'fr',round(fr,2))
    for k in range(5):
        top=np.argsort(zs[k])[::-1][:6]
        print('  band',k,[(FGRID[t],round(zs[k][t],1),round(FGRID[t]/fr,2)) for t in top])
    def zat(f,k):
        idx=np.where(np.abs(FGRID-f)<=0.01*f+1)[0]; return zs[k][idx].max() if len(idx) else np.nan
    for name,mult in [('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('3bpfi',3*o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('3bpfo',3*o['bpfo']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf'])]:
        print('   ',name,[round(float(zat(mult*fr,k)),1) for k in range(5)])
