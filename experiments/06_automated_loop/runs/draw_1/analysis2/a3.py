import sys; sys.path.insert(0,'.')
import numpy as np, torch, torch.nn as nn
from iter1 import Net
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
names=['N','IR','B','OR']
np.set_printoptions(precision=1,suppress=True)
for i in range(20):
    net=Net(float(rpm[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        x=x-x.mean(); e=net.pool(net.absum(torch.relu(net.fb(x)))); K=net.K
        z=torch.relu(net.fourier(e[:, :K])); m=nn.functional.max_pool1d(z.reshape(K,1,-1),8,8).view(1,K,net.F)
        zs=nn.functional.layer_norm(m,(net.F,),eps=1e-30) if len(sys.argv)>1 else net.norm(m); g=net.gather(zs).view(K,1,-1); g=nn.functional.max_pool1d(g,net.S,net.S).view(K,3)
        lvl=e.mean(-1)[0]; rdb=20*np.log10((lvl[:K]/lvl[K]).numpy())
    g=g.numpy()
    print(f"{i:2d} {names[y[i]]:3s} IR {g[:,0]} FTF {g[:,1]} OR {g[:,2]} rdb {rdb}")
