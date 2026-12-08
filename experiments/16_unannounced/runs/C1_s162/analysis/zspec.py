import sys; sys.path.insert(0,'/tmp/wsp16/C1_s162')
import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders(); print(o)
def zs(net,x):
    x=torch.tensor(x)[None,None]
    yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
    B,K,_=z.shape; m=nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,net.F)
    return net.norm(m)[0].numpy()
for i in range(6):
    fr=R[i]/60; net=HandNet(R[i]); Z=zs(net,X[i])
    def at(f):
        idx=np.where(np.abs(FGRID-f)<=0.01*f+1)[0]; return Z[:,idx].max(1) if len(idx) else np.full(5,np.nan)
    rows={'1x':fr,'2x':2*fr,'BPFI':o['bpfi']*fr,'2BPFI':2*o['bpfi']*fr,'3BPFI':3*o['bpfi']*fr,'BPFI-1x':(o['bpfi']-1)*fr,'BPFI+1x':(o['bpfi']+1)*fr,
          '2BPFI-1x':(2*o['bpfi']-1)*fr,'2BPFI+1x':(2*o['bpfi']+1)*fr,'BPFO':o['bpfo']*fr,'2BPFO':2*o['bpfo']*fr,'3BPFO':3*o['bpfo']*fr,'BSF':o['bsf']*fr,'2BSF':2*o['bsf']*fr,'4BSF':4*o['bsf']*fr}
    print(f"#{i} y={y[i]} rpm={R[i]} rms={X[i].std():.3f} kurt={((X[i]-X[i].mean())**4).mean()/X[i].var()**2:.2f}")
    for k,f in rows.items(): print(f"  {k:9s}{f:7.1f}Hz", np.round(at(f),1))
    top=np.argsort(Z.max(0))[::-1][:6]; print('  top bins',[(FGRID[j],round(float(Z.max(0)[j]),1),int(Z[:,j].argmax())) for j in top])
