import numpy as np, torch, sys, os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib; mod=importlib.import_module(sys.argv[1])
from t2w_base import NPH, FGRID
d=np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'cases.npz')); X,y,rpm=d['X'],d['y'],d['rpm']
for i in [int(a) for a in sys.argv[2:]]:
    net=mod.Net(float(rpm[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        B,K,_=z.shape; m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),NPH,NPH).view(B,K,net.F)
        zs=net.norm(m); g=net.slotmax(net.gather(zs).view(B*K,1,-1)).view(B,K,net.nl)
    print('case',i,'y',y[i])
    print('   ', ' '.join(f'{c}{m:.2f}' for c,m,_,_ in net.lines))
    for k in range(K): print('  b%d'%k,' '.join(f'{v:7.2f}' for v in g[0,k].tolist()))
