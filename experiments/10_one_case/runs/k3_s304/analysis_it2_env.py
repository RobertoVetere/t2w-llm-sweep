import numpy as np, torch, torch.nn as nn
from t2w_base import HandNet, NPH, FGRID, fault_orders
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
o=fault_orders(); print({k:round(v,3) for k,v in o.items()})
for i in [0,1,2,7]:
    b=HandNet(float(r[i])); fr=r[i]/60
    x=torch.tensor(X[i:i+1,None,:])
    with torch.no_grad():
        e=b.pool(b.absum(torch.relu(b.fb(x)))); z=torch.relu(b.fourier(e)); m=nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(5,b.F); zs=b.norm(m).numpy()
    for k in range(5):
        top=np.argsort(zs[k])[::-1][:6]
        print(i,y[i],'band',k,' '.join(f'{FGRID[t]/fr:.2f}x:{zs[k,t]:.1f}' for t in top))
