import numpy as np, torch
import t2w_base as t
d=np.load('cases.npz'); X=d['X'];y=d['y'];rpm=d['rpm']
print(y,rpm)
o=t.fault_orders()
for i in range(6):
    net=t.HandNet(int(rpm[i])); 
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        e=net.pool(net.absum(torch.relu(net.fb(x))))[0]
        z=torch.relu(net.fourier(e)); K=z.shape[0]
        m=torch.nn.functional.max_pool1d(z.view(K,1,-1),t.NPH,t.NPH).view(K,net.F)
        zs=net.norm(m).numpy()
    fr=rpm[i]/60
    print(i,y[i],'rms',X[i].std(),'kurt',((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    for k in range(5):
        s=[]
        for nm,mult in [('fr',1),('2fr',2),('bpfi',o['bpfi']),('2bpfi',2*o['bpfi']),('3bpfi',3*o['bpfi']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('bpfo',o['bpfo'])]:
            f=mult*fr; j=np.abs(t.FGRID-f)<=0.01*f+1
            s.append('%s %.1f'%(nm,zs[k][j].max()))
        print('  band',k,' '.join(s))
print('----')
i=0
net=t.HandNet(1730); fr=1730/60
x=torch.tensor(X[i:i+1,None])
with torch.no_grad():
    e=net.pool(net.absum(torch.relu(net.fb(x))))[0]
    z=torch.relu(net.fourier(e)); K=z.shape[0]
    m=torch.nn.functional.max_pool1d(z.view(K,1,-1),t.NPH,t.NPH).view(K,net.F)
    zs=net.norm(m).numpy()
for k in (0,1):
    idx=np.where(zs[k]>2)[0]
    print(k,[(t.FGRID[j],round(t.FGRID[j]/fr,2),round(float(zs[k][j]),1)) for j in idx])
print(o:=t.fault_orders(), fr)
