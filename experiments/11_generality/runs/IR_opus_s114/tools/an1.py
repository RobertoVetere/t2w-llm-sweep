import sys; sys.path.insert(0,'/tmp/wsp11/IR_opus_s114')
import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('/tmp/wsp11/IR_opus_s114/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
print(y,R)
for i in range(6):
    net=HandNet(float(R[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(5,-1); zs=net.norm(m).numpy()
    fr=R[i]/60; o=fault_orders()
    print('case',i,y[i],'rms',X[i].std(),'kurt',((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    for k in range(2):
        top=np.argsort(-zs[k])[:12]
        print(' band',k,[(int(FGRID[t]),round(FGRID[t]/fr,2),round(float(zs[k,t]),1)) for t in top])
        def zat(f): 
            idx=np.where(np.abs(FGRID-f)<=0.01*f+1)[0]; return round(float(zs[k,idx].max()),1) if len(idx) else None
        b=o['bpfi']
        print('   BPFI-fr,BPFI,BPFI+fr,2BPFI-fr,2BPFI,2BPFI+fr,3BPFI', [zat(b*fr+s*fr) for s in (-1,0,1)], [zat(2*b*fr+s*fr) for s in (-1,0,1)], zat(3*b*fr))
