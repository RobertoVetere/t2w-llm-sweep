import numpy as np, torch, t2w_base as tb, iter1
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    x=torch.tensor(X[i:i+1,None])
    o=iter1.Net(float(rpm[i]))(x)[0]; o1=tb.HandNet(float(rpm[i]))(x)[0]
    print(i,y[i],o.numpy().round(2),'pred',int(o.argmax()),'| v1 B/OR',o1[2:].numpy().round(2))
