import numpy as np, torch, torch.nn as nn
from iter1 import Net
from t2w_base import FGRID, BANDS, fault_orders, NPH
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(6):
    net=Net(R[i]); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(5,-1); zs=net.norm(m).numpy()
    fr=R[i]/60
    print(i,y[i],R[i],'fr',round(fr,2),'ftf',round(o['ftf']*fr,1),'bsf',round(o['bsf']*fr,1),'bpfo',round(o['bpfo']*fr,1),'bpfi',round(o['bpfi']*fr,1))
    for k in range(2):
        top=np.argsort(-zs[k])[:12]
        print('  band',BANDS[k],[(int(FGRID[j]),round(float(zs[k,j]),1)) for j in sorted(top)])
    print('  slots',net.slotmax(net.gather(torch.tensor(zs)).view(5,1,-1)).view(5,-1).numpy().round(2)[:2])
