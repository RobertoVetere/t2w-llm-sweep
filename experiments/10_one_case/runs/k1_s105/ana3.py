import numpy as np, torch, torch.nn as nn
from iter1 import Net, protected_orders
from t2w_base import FGRID, BANDS, fault_orders, NPH
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=fault_orders()
def zsp(i):
    net=Net(R[i]); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=nn.functional.max_pool1d(z.view(5,1,-1),NPH,NPH).view(5,-1); return net.norm(m).numpy()
def fam(fr, orders, tdn=0.04, tup=0.01):
    prot=np.array(protected_orders())*fr
    ok=np.zeros(len(FGRID),bool)
    for m in orders:
        f0=m*fr; ok|=(FGRID>=f0*(1-tdn)-1)&(FGRID<=f0*(1+tup)+1)
    ok&=~(np.abs(FGRID[:,None]-prot[None]).min(1)<4)
    return np.where(ok)[0]
b,f=o['bsf'],o['ftf']
for i in range(6):
    zs=zsp(i); fr=R[i]/60
    for name,ords in [('cage',[f]),('spinA',[b,2*b]),('spinB',[b,2*b,b+f,2*b-f,2*b+f])]:
        idx=fam(fr,ords)
        print(i,name,FGRID[idx].astype(int).tolist() if i in(0,) else '', zs[:,idx].max(1).round(2))
