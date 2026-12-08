import numpy as np, torch, sys
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
for i in range(6):
    net=tb.HandNet(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    yy=torch.relu(net.fb(x)); s=net.fb(x)[:,0::2]  # band signals
    K=(s**4).mean(-1)/(s**2).mean(-1)**2
    e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e)); B,Kb,_=z.shape
    m=torch.nn.functional.max_pool1d(z.view(B*Kb,1,-1),8,8).view(B,Kb,net.F); zs=net.norm(m)[0].numpy()
    fr=rpm[i]/60
    def zat(order):
        f0=order*fr; tol=0.01*f0+1; idx=np.abs(tb.FGRID-f0)<=tol; return zs[:,idx].max(1)
    names={'ftf':o['ftf'],'2ftf':2*o['ftf'],'3ftf':3*o['ftf'],'bsf':o['bsf'],'2bsf':2*o['bsf'],'2bsf-ftf':2*o['bsf']-o['ftf'],'2bsf+ftf':2*o['bsf']+o['ftf'],'bsf-ftf':o['bsf']-o['ftf'],'bsf+ftf':o['bsf']+o['ftf'],'1x':1,'bpfi':o['bpfi'],'bpfo':o['bpfo']}
    print(i,y[i],'kurt',K.numpy().round(1))
    for n,v in names.items(): print('   %-9s'%n, zat(v)[:3].round(1))
