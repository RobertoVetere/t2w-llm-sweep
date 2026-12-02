import numpy as np, torch, torch.nn as nn, sys
sys.path.insert(0,'/tmp/wsp11/IR_opus_s113')
from t2w_base import *
d=np.load('/tmp/wsp11/IR_opus_s113/cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
for i in [0,1,4]:
    net=HandNet(rpm[i]); fr=rpm[i]/60
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        B,K,_=z.shape; m=nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,net.F); zs=net.norm(m)[0].numpy()
    print('case',i,'fr',fr,'2BPFI',2*fault_orders()['bpfi']*fr,'3BPFO',3*fault_orders()['bpfo']*fr,'11fr',11*fr)
    for f in range(295,335):
        print(f, np.round(zs[:2,f-5],1))
