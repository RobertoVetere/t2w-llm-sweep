import numpy as np, torch, sys
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz')
for i in range(6):
    net=iter1.Net(float(d['rpm'][i]))
    with torch.no_grad():
        out=net(torch.tensor(d['X'][i:i+1])); print(i,d['y'][i],out.numpy().round(2),out.argmax().item())
