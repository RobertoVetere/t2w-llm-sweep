import numpy as np, torch, t2w_base as b
d=np.load('cases.npz'); X=d['X'];rpm=d['rpm']
o=b.fault_orders()
for i in range(5):
    net=b.HandNet(float(rpm[i])); fr=rpm[i]/60
    x=torch.tensor(X[i]).view(1,1,-1)
    y=torch.relu(net.fb(x)); e=net.pool(net.absum(y)); z=torch.relu(net.fourier(e))
    m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,-1); zs=net.norm(m).numpy()
    def at(mult):
        f0=mult*fr; tol=0.01*f0+1; idx=np.abs(b.FGRID-f0)<=tol; return zs[:,idx].max(1).round(1)
    print(i,'BPFI',at(o['bpfi']),'BPFI-1',at(o['bpfi']-1),'BPFI+1',at(o['bpfi']+1),'3BPFI',at(3*o['bpfi']))
    print('  BPFO',at(o['bpfo']),'2BPFO',at(2*o['bpfo']),'4BPFO',at(4*o['bpfo']))
    k=zs.argmax(1); print('  max bins',b.FGRID[k], zs.max(1).round(1), 'orders',(b.FGRID[k]/fr).round(2))
