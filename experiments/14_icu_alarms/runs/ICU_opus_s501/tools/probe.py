import sys, numpy as np, torch, math
sys.path.insert(0,'/tmp/wsp14/ICU_opus_s501')
import importlib
mod = importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 't2w_base')
d=np.load('/tmp/wsp14/ICU_opus_s501/cases.npz'); X=torch.tensor(d['X']); y=d['y']
net=mod.Net().eval()
with torch.no_grad(): out=net(X)
for i in range(6): print(i,y[i],out[i].numpy().round(2), 'OK' if (out[i,1]>out[i,0])==bool(y[i]) else 'WRONG')
