import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
def feats(x,r):
    net=HandNet(float(r))
    xt=torch.tensor(x[None,None],dtype=torch.float32)
    with torch.no_grad():
        yb=torch.relu(net.fb(xt)); e=net.pool(net.absum(yb))
        z=torch.relu(net.fourier(e)); B,K,_=z.shape
        m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(K,net.F).numpy()
    e=e[0].numpy(); fr=r/60
    k=np.round(FGRID/fr); sync=np.abs(FGRID-k*fr)<=1.0+0.01*FGRID
    out=[]
    for b in range(K):
        out.append((np.sqrt((m[b,~sync]**2).mean())/e[b].mean(), np.sqrt((m[b,sync]**2).mean())/e[b].mean()))
    return np.array(out)
rng=np.random.default_rng(1)
G=np.mean([feats(rng.standard_normal(WIN).astype(np.float32),1750) for _ in range(5)],0)
print('gauss nonsync', (G[:,0]*1e3).round(2),'sync',(G[:,1]*1e3).round(2))
for i in range(8):
    f=feats(X[i],rpm[i]); print(i,y[i],'nonsync/G',(f[:,0]/G[:,0]).round(2),'sync/G',(f[:,1]/G[:,1]).round(2))
