import numpy as np, torch, torch.nn as nn
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
print(y,rpm)
o=tb.fault_orders()
for i in range(6):
    net=tb.HandNet(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        B,K,_=z.shape; m=nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,net.F); zs=net.norm(m)[0].numpy()
    fr=rpm[i]/60
    print('win',i,y[i],'fr',fr)
    for k in range(2):
        row=[]
        for h in [1,2,3,4,5]:
            f0=h*o['bpfo']*fr; tol=0.01*f0+1; idx=np.abs(tb.FGRID-f0)<=tol
            row.append(zs[k,idx].max())
        top=np.argsort(zs[k])[::-1][:6]
        print(' band',k,'BPFO h1-5',np.round(row,1),'top',[(tb.FGRID[j],round(float(zs[k,j]),1)) for j in top])
