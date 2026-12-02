import sys; sys.path.insert(0,'/tmp/wsp11/IR_opus_s114')
import numpy as np, torch
from iter2 import Net, ir_template
from t2w_base import HandNet
print(ir_template())
d=np.load('/tmp/wsp11/IR_opus_s114/cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i]).view(1,1,-1)
    o=Net(float(d['rpm'][i]))(x)[0].numpy(); o1=HandNet(float(d['rpm'][i]))(x)[0].numpy()
    print(i,d['y'][i],np.round(o,3),o.argmax(),'B/OR equal v1:',np.allclose(o[2:],o1[2:],atol=1e-5))
for r in (1730,1750,1772,1797):
    x=torch.randn(3,1,24000); print(r,np.allclose(Net(r)(x)[:,2:],HandNet(r)(x)[:,2:],atol=1e-5))
