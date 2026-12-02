import sys; sys.path.insert(0,'.')
import numpy as np, torch
from t2w_base import *
import torch.nn as nn
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
print(y,R)
o=fault_orders()
for i in range(8):
    net=HandNet(float(R[i])); fr=R[i]/60
    x=torch.tensor(X[i][None,None])
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        Bn,K,_=z.shape; m=nn.functional.max_pool1d(z.view(Bn*K,1,-1),NPH,NPH).view(Bn,K,net.F); zs=net.norm(m)[0].numpy()
    def win(f0,lo,hi):
        idx=np.where((FGRID>=f0*lo-1)&(FGRID<=f0*hi+1))[0]; return zs[:,idx].max(1)
    out=[]
    for name,mult,lo,hi in [('bsf',o['bsf'],.94,1.01),('2bsf',2*o['bsf'],.94,1.01),('3bsf',3*o['bsf'],.94,1.01),('4bsf',4*o['bsf'],.94,1.01),('ftf',o['ftf'],.94,1.01),('bpfi',o['bpfi'],.99,1.01),('bpfo',o['bpfo'],.99,1.01),('2bpfo',2*o['bpfo'],.99,1.01),('1x',1,.99,1.01)]:
        out.append(f"{name}:{win(mult*fr,lo,hi).max():.1f}")
    # top peaks in best band
    k=np.argmax(zs.max(1)); top=np.argsort(zs[1])[::-1][:6]
    print(i,y[i],' '.join(out),' top b2:',[(FGRID[t]/fr, round(float(zs[1,t]),1)) for t in top])
