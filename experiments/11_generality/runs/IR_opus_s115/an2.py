import numpy as np, torch
from iter1 import Net
from t2w_base import FGRID, BANDS, fault_orders
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=fault_orders(); print(o)
def zspec(i):
    n=Net(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    yv=torch.relu(n.fb(x)); e=n.pool(n.absum(yv)); z=torch.relu(n.fourier(e))
    B,K,_=z.shape
    m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,n.F)
    return n.norm(m)[0].numpy(), n
for i in range(6):
    zs,n=zspec(i); fr=rpm[i]/60
    out,sc=n(torch.tensor(X[i:i+1,None]),return_scores=True)
    print(i,y[i],rpm[i],sc.numpy().round(2))
    for k in range(2):
        top=np.argsort(zs[k])[::-1][:12]
        print('  band',BANDS[k],[(round(FGRID[t]/fr,2),round(float(zs[k][t]),1)) for t in top])
