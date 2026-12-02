import sys; sys.path.insert(0,'/tmp/wsp11/OR_opus_s132')
import numpy as np, torch
from t2w_base import *
d=np.load('/tmp/wsp11/OR_opus_s132/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
print(y,R)
o=fault_orders()
for i in range(6):
    net=HandNet(float(R[i])); fr=R[i]/60
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(net.K,1,-1),NPH,NPH).view(1,net.K,net.F)
        zs=net.norm(m)[0].numpy()
    print('case',i,y[i],'rms',X[i].std())
    for k in range(5):
        def zat(f0):
            tol=0.01*f0+1; idx=np.abs(FGRID-f0)<=tol; return zs[k][idx].max()
        hs=[zat(h*o['bpfo']*fr) for h in range(1,6)]
        top=np.argsort(zs[k])[::-1][:6]
        print(' band',k,'BPFO h1..5',np.round(hs,1),'top',[(int(FGRID[t]),round(float(zs[k][t]),1)) for t in top], 'ftf',round(fr*o['ftf'],1))
