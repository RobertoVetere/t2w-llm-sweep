import sys; sys.path.insert(0,'/tmp/wsp16/C0_s186')
import numpy as np, torch, torch.nn as nn
import t2w_base as T
d=np.load('/tmp/wsp16/C0_s186/cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=T.fault_orders()
for i in range(5):
    net=T.HandNet(int(R[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        e=net.pool(net.absum(torch.relu(net.fb(x)))); z=torch.relu(net.fourier(e))
        m=nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,-1); zs=net.norm(m).numpy()
    fr=R[i]/60
    out=[]
    for name,mult in [('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('3bpfi',3*o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('3bpfo',3*o['bpfo'])]:
        f0=mult*fr; idx=np.where(np.abs(T.FGRID-f0)<=0.01*f0+1)[0]
        out.append(f"{name}:{zs[:,idx].max(1).round(1).tolist()}")
    print(i,R[i],'maxz',zs.max(1).round(1).tolist(), 'argmax Hz',T.FGRID[zs.argmax(1)].tolist()); print('  ','\n   '.join(out))
