import numpy as np, torch, torch.nn as nn
from t2w_base import *
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
o=fault_orders(); F,B_,P,ft=o['bpfo'],o['bsf'],o['bpfi'],o['ftf']
cands={'FTF':ft,'2FTF':2*ft,'3FTF':3*ft,'4FTF':4*ft,'BSF':B_,'BSF-F':B_-ft,'BSF+F':B_+ft,'2BSF':2*B_,'2BSF-F':2*B_-ft,'2BSF+F':2*B_+ft,'BPFO':F,'BPFO-F':F-ft,'BPFO+F':F+ft,'2BPFO':2*F,'3BPFO':3*F,'BPFI':P,'1x':1,'2x':2,'3x':3,'4x':4}
def zs(net,x):
    with torch.no_grad():
        yv=torch.relu(net.fb(x)); e=net.pool(net.absum(yv)); z=torch.relu(net.fourier(e))
        Bn,K,_=z.shape; m=nn.functional.max_pool1d(z.view(Bn*K,1,-1),NPH,NPH).view(Bn,K,net.F)
        return net.norm(m).numpy()
print('win y band ' + ' '.join('%6s'%k for k in cands))
for i in range(8):
    net=HandNet(float(r[i])); fr=r[i]/60
    Z=zs(net,torch.tensor(X[i:i+1,None,:]))[0]
    for k in range(3):
        vals=[]
        for n,m in cands.items():
            f0=m*fr; tol=0.01*f0+1; idx=np.where(np.abs(FGRID-f0)<=tol)[0]
            vals.append(Z[k,idx].max() if len(idx) else np.nan)
        print('%d %d %d '%(i,y[i],k)+' '.join('%6.1f'%v for v in vals))
