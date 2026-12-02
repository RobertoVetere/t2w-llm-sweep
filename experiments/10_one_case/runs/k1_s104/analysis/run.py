import numpy as np, sys, torch
sys.path.insert(0,'.')
from iter1 import Net
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in range(6):
    n=Net(float(rpm[i])); o,sc,k=n(torch.tensor(X[i]).view(1,1,-1),return_scores=True)
    print(i,y[i],int(o.argmax()),o.numpy().round(2),k.numpy().round(1))
# synthetic sanity: periodic OR impacts should stay OR
fs=48000;t=np.arange(24000)/fs;fr=1750/60
from t2w_base import fault_orders
bp=fault_orders()['bpfo']*fr;x=np.random.randn(24000)*0.05
for tk in np.arange(0,0.5,1/bp):
    j=int(tk*fs);n_=min(400,24000-j);x[j:j+n_]+=np.exp(-np.arange(n_)/40)*np.sin(2*np.pi*3500*np.arange(n_)/fs)
o=Net(1750.)(torch.tensor(x,dtype=torch.float32).view(1,1,-1));print('synthetic OR',o.numpy().round(2),int(o.argmax()))
