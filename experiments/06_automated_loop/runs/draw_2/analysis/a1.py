import numpy as np, torch, sys
sys.path.insert(0,'.')
from iter1 import Net
from t2w_base import fault_orders, FGRID
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y, rpm)
o=fault_orders()
for i in range(20):
    net=Net(float(rpm[i]))
    with torch.no_grad():
        lg,info=net(torch.tensor(X[i:i+1,None]),return_scores=True)
    print(i,y[i],rpm[i],np.round(lg.numpy()[0],2),'kmax %.1f'%info['kmax'].item(),np.round(info['ev'].numpy()[0],1))
