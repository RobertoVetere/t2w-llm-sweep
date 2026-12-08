import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(6):
    net=HandNet(float(R[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(5,-1); zs=net.norm(m).numpy()
    fr=R[i]/60
    def at(f):
        tol=0.01*f+1; idx=np.abs(FGRID-f)<=tol; return zs[:,idx].max(1) if idx.any() else np.full(5,np.nan)
    print(i,y[i],R[i],'rms',X[i].std(),'kurt',((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    for name,f in [('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('3bpfi',3*o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('2bpfi-1',2*o['bpfi']-1),('2bpfi+1',2*o['bpfi']+1),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('3bpfo',3*o['bpfo']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf']),('1x',1),('2x',2)]:
        print(f'  {name:8s}',np.round(at(f*fr),1))
    print('  top bins band0', [(FGRID[j],round(zs[0,j],1)) for j in np.argsort(-zs[0])[:6]])
