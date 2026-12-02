import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm)
o=fault_orders()
for i in range(6):
    net=HandNet(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=nn.functional.max_pool1d(z.view(net.K,1,-1),NPH,NPH).view(1,net.K,net.F); zs=net.norm(m)[0].numpy()
    fr=rpm[i]/60
    print('case',i,y[i],'rms',X[i].std())
    for k in range(3):
        def zat(f):
            idx=np.where(np.abs(FGRID-f)<=0.01*f+1)[0]; return zs[k,idx].max() if len(idx) else np.nan
        row=[('1x',fr),('2x',2*fr),('3x',3*fr),('BPFI',o['bpfi']*fr),('BPFI-1',(o['bpfi']-1)*fr),('BPFI+1',(o['bpfi']+1)*fr),('2BPFI',2*o['bpfi']*fr),('2BPFI-1',(2*o['bpfi']-1)*fr),('2BPFI+1',(2*o['bpfi']+1)*fr),('3BPFI',3*o['bpfi']*fr),('BSF',o['bsf']*fr),('2BSF',2*o['bsf']*fr),('4BSF',4*o['bsf']*fr),('BPFO',o['bpfo']*fr),('2BPFO',2*o['bpfo']*fr)]
        print(' band',BANDS[k],' '.join(f'{n}={zat(f):.1f}' for n,f in row))
        top=np.argsort(zs[k])[::-1][:8]; print('   top',[(FGRID[t],round(float(zs[k,t]),1)) for t in top])
