import numpy as np, torch, iter1
d=np.load('cases.npz')
for i in range(6):
    n=iter1.Net(float(d['rpm'][i])).eval()
    with torch.no_grad(): x=torch.tensor(d['X'][i:i+1]); print(i,d['y'][i],n(x).numpy().round(2),n.cage(x).numpy().round(2))
