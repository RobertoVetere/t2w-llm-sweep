import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp16/C0_s181')
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(X.shape,y,rpm)
net=tb.HandNet(float(rpm[0]))
x=torch.tensor(X[:,None,:])
with torch.no_grad():
    yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
    B,K,_=z.shape; m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,net.F); zs=net.norm(m)
fr=rpm[0]/60; o=tb.fault_orders()
for k in range(K):
    for b in range(B):
        i=np.argsort(-zs[b,k].numpy())[:4]
        print(k,b,[(tb.FGRID[j],round(float(zs[b,k,j]),1), round(tb.FGRID[j]/fr,2)) for j in i])
