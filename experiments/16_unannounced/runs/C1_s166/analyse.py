import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
for i in range(6):
    net=tb.HandNet(float(R[i])); x=torch.tensor(X[i]).view(1,1,-1)
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(1,5,net.F); zs=net.norm(m)[0].numpy()
    fr=R[i]/60
    row=[]
    for name,mult in [('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('4bpfo',4*o['bpfo']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf'])]:
        f0=mult*fr; tol=0.01*f0+1; idx=np.abs(tb.FGRID-f0)<=tol
        row.append(f"{name}:{zs[:3,idx].max(1).round(1).tolist()}")
    print(i,y[i],R[i],' '.join(row))
