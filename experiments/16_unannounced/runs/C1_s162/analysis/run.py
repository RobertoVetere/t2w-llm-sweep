import sys; sys.path.insert(0,'/tmp/wsp16/C1_s162')
import numpy as np, torch
from iter1 import Net
d=np.load('/tmp/wsp16/C1_s162/cases.npz')
for i in range(6):
    out=Net(int(d['rpm'][i]))(torch.tensor(d['X'][i])[None,None])[0]
    print(i,d['y'][i],int(out.argmax()),np.round(out.numpy(),2))
