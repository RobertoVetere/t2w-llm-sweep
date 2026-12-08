import sys; sys.path.insert(0,'/tmp/wsp18/C1_s202')
import numpy as np, torch
from iter1 import Net
d=np.load('/tmp/wsp18/C1_s202/cases.npz')
for i in range(6):
    out=Net(d['rpm'][i])(torch.tensor(d['X'][i]).view(1,1,-1))[0]
    print(i,d['y'][i],out.argmax().item(),[round(v,2) for v in out.tolist()])
