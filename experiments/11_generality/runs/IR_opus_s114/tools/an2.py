import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp11/IR_opus_s114')
from iter2 import Net, ir_template
from t2w_base import FGRID, fault_orders
d=np.load('/tmp/wsp11/IR_opus_s114/cases.npz')
X,y,rpm=d['X'],d['y'],d['rpm']
print(ir_template(), fault_orders())
for i in range(6):
    net=Net(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
    m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,net.F); zs=net.norm(m)
    g=net.slotmax(net.gather(zs).view(5,1,-1)).view(5,net.nh)
    np.set_printoptions(precision=2,suppress=True)
    print(i,y[i],rpm[i]); print(g[:2].numpy())
    fr=rpm[i]/60
    for k in range(2):
        top=np.argsort(-zs[k].numpy())[:8]
        print(' band',k,[(round(FGRID[t]/fr,2),round(float(zs[k,t]),1)) for t in top])
