import numpy as np, torch, sys
sys.path.insert(0,'.')
from iter1 import Net
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    n=Net(float(rpm[i])); o,f=n(torch.tensor(X[i:i+1,None]),return_scores=True)
    print(i,y[i],o.numpy().round(2),'pred',o.argmax().item(),'frac',f.item())
