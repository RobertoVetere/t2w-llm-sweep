import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm)
o=fault_orders()
for i in range(6):
    net=HandNet(rpm[i]); fr=rpm[i]/60
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        B,K,_=z.shape; m=nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,net.F); zs=net.norm(m)[0].numpy()
    def at(f):
        idx=np.where(np.abs(FGRID-f)<=0.01*f+1)[0]; return zs[:,idx].max(1)
    print('case',i,'y',y[i])
    for name,mult in [('fr',1),('2fr',2),('BPFI',o['bpfi']),('BPFI-fr',o['bpfi']-1),('BPFI+fr',o['bpfi']+1),('2BPFI',2*o['bpfi']),('2BPFI-fr',2*o['bpfi']-1),('2BPFI+fr',2*o['bpfi']+1),('3BPFI',3*o['bpfi']),('BPFI-2fr',o['bpfi']-2),('BPFI+2fr',o['bpfi']+2)]:
        print(f'  {name:9s} {mult*fr:6.1f}', np.round(at(mult*fr),1))
    top=np.argsort(zs[1])[::-1][:10]; print('  top band1', [(FGRID[t],round(zs[1,t],1)) for t in top])
    top=np.argsort(zs[0])[::-1][:10]; print('  top band0', [(FGRID[t],round(zs[0,t],1)) for t in top])
