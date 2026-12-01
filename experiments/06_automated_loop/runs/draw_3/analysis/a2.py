import sys; sys.path.insert(0,'.')
import numpy as np, torch
from iter1 import Net
from t2w_base import fault_orders, BANDS
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(20):
    n=Net(float(R[i])); x=torch.tensor(X[i]).view(1,1,-1)
    out,sc,ex,g=n(x,return_parts=True)
    s=X[i]-X[i].mean(); k=((s**4).mean()/(s**2).mean()**2)
    # band kurtosis 1-6k
    b=n.base; yy=b.fb(x)[0,2].numpy(); kb=((yy**4).mean()/(yy**2).mean()**2)
    yy2=b.fb(x)[0,0].numpy(); kb0=((yy2**4).mean()/(yy2**2).mean()**2)
    print(i,y[i],int(R[i]),'ex%.1f'%ex.item(),'kurt %.1f k1-3k %.1f k3-6k %.1f'%(k,kb0,kb),'rms %.3f'%s.std(),np.round(out[0].numpy(),2))
