import sys; sys.path.insert(0,'/tmp/wsp11/OR_opus_s135')
import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet
d=np.load('/tmp/wsp11/OR_opus_s135/cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i]).view(1,1,-1)
    o=Net(int(d['rpm'][i]))(x)[0].numpy(); o0=HandNet(int(d['rpm'][i]))(x)[0].numpy()
    print(i,d['y'][i],np.round(o,2),o.argmax(),'| v1',np.round(o0,2))
