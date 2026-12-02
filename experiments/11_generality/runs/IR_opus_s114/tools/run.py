import sys; sys.path.insert(0,'/tmp/wsp11/IR_opus_s114')
import numpy as np, torch
from iter1 import Net, ir_template
from t2w_base import HandNet, fault_orders
print(fault_orders()); print(ir_template())
d=np.load('/tmp/wsp11/IR_opus_s114/cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i]).view(1,1,-1)
    o=Net(float(d['rpm'][i]))(x)[0].numpy(); o1=HandNet(float(d['rpm'][i]))(x)[0].numpy()
    print(i,d['y'][i],np.round(o,2),o.argmax(),' v1 B/OR',np.round(o1[2:],2))
