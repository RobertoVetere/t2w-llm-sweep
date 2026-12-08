import numpy as np, torch, sys
sys.path.insert(0,'.')
from iter1 import Net
d=np.load('cases.npz')
for i in range(6):
    o=Net(float(d['rpm'][i]))(torch.tensor(d['X'][i:i+1,None]))[0]
    print(i,d['y'][i],o.numpy().round(2),int(o.argmax()))
