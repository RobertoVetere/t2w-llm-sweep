import numpy as np, torch
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders(); print(o)
for i in range(5):
    net=tb.HandNet(float(rpm[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(net.K,1,-1),8,8).view(net.K,-1); zs=net.norm(m).numpy()
    fr=rpm[i]/60
    out=[]
    for name,mult in [('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('3bpfi',3*o['bpfi']),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('4bpfo',4*o['bpfo'])]:
        f0=mult*fr; idx=np.where(np.abs(tb.FGRID-f0)<=0.01*f0+1)[0]
        out.append((name, np.round(zs[:,idx].max(1),2).tolist()))
    print(i, rpm[i], 'bandmax',np.round(zs.max(1),1).tolist()); [print('  ',a) for a in out]
