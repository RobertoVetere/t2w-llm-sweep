import numpy as np, torch
from iter1 import Net
from t2w_base import CLASSES
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
for s in [0.1,1,9.81,1000]:
    print('scale',s)
    for i in range(8):
        n=Net(float(r[i])); o=n(torch.tensor(s*X[i:i+1,None,:]))[0].numpy()
        print(' ',i,CLASSES[y[i]],CLASSES[o.argmax()],np.round(o,2))
