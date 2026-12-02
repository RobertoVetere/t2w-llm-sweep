import numpy as np, torch
from t2w_base import HandNet, CLASSES
from iter1 import Net
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
for i in range(8):
    x=torch.tensor(X[i:i+1,None,:])
    o1=HandNet(float(r[i]))(x)[0].numpy(); o2=Net(float(r[i]))(x)[0].detach().numpy()
    print(i,CLASSES[y[i]],'v1',CLASSES[o1.argmax()],'iter1',CLASSES[o2.argmax()],np.round(o2,2))
