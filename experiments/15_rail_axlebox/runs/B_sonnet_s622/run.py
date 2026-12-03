import numpy as np, torch, iter1
d=np.load('cases.npz'); X=d['X'];rpm=d['rpm']
for i in range(6):
    net=iter1.Net(int(rpm[i])).eval()
    with torch.no_grad(): print(i,d['y'][i],net(torch.tensor(X[i:i+1])).numpy().round(2))
