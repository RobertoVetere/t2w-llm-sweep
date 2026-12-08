import sys; sys.path.insert(0,'/tmp/wsp16/C1_s163')
import numpy as np, torch
from iter1 import Net
from t2w_base import HandNet
d=np.load('/tmp/wsp16/C1_s163/cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i][None,None])
    with torch.no_grad(): l=Net(d['rpm'][i])(x)[0].numpy(); l0=HandNet(d['rpm'][i])(x)[0].numpy()
    print(i,d['y'][i],l.round(2),l.argmax(),'v1B',l0[2].round(2))
