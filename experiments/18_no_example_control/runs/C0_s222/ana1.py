import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
print(y,R)
o=tb.fault_orders(); print(o)
for i in range(5):
    net=tb.HandNet(float(R[i]))
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(5,net.F); zs=net.norm(m).numpy()
    fr=R[i]/60
    print(i,'max z per band',zs.max(1).round(1),'argmax Hz',tb.FGRID[zs.argmax(1)], 'in orders',(tb.FGRID[zs.argmax(1)]/fr).round(2))
    # quantiles
    print('  q99 per band',np.quantile(zs,0.99,axis=1).round(1))
    # B-related freqs
    for nm,mult in [('BSF',o['bsf']),('2BSF',2*o['bsf']),('2BSF-FTF',2*o['bsf']-o['ftf']),('2BSF+FTF',2*o['bsf']+o['ftf']),('3BSF',3*o['bsf']),('4BSF',4*o['bsf']),('BSF+-FTF',o['bsf']+o['ftf'])]:
        f0=mult*fr; idx=np.abs(tb.FGRID-f0)<=0.02*f0+1
        print('  ',nm,round(f0,1),zs[:,idx].max(1).round(1))
    out,sc=net(x,return_scores=True); print('  scores',sc.numpy().round(2))
