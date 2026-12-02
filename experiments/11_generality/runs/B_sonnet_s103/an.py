import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz');X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm,X.std(1))
o=fault_orders();print(o)
for i in range(6):
    fr=rpm[i]/60
    x=torch.tensor(X[i:i+1,None])
    n=HandNet(float(rpm[i]))
    with torch.no_grad(): out,sc=n(x,True)
    print(i,y[i],sc.numpy().round(2))
    # envelope spectrum z per band
    with torch.no_grad():
        yy=torch.relu(n.fb(x)); e=n.pool(n.absum(yy))
        z=torch.relu(n.fourier(e)); B,K,_=z.shape
        m=torch.nn.functional.max_pool1d(z.view(K,1,-1),NPH,NPH).view(1,K,n.F)
        zs=n.norm(m)[0].numpy()
    for k in range(5):
        top=np.argsort(-zs[k])[:4]
        print('  band',BANDS[k],[(FGRID[t],round(float(zs[k,t]),1),round(FGRID[t]/fr,2)) for t in top])
