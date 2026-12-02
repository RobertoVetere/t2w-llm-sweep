import numpy as np,torch,iter1,t2w_base as T
d=np.load('cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i])[None,None]
    n=iter1.Net(float(d['rpm'][i]))
    print(i,d['y'][i],n(x).detach().numpy().round(2))
