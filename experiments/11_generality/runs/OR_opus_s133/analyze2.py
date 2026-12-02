import numpy as np, torch, torch.nn as nn
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders(); print({k:round(v,4) for k,v in o.items()})
# overlap table: OR harmonics vs other characteristic lines (orders)
others={'BPFI':o['bpfi'],'2BPFI':2*o['bpfi'],'3BPFI':3*o['bpfi'],'BPFI-1':o['bpfi']-1,'BPFI+1':o['bpfi']+1,
 'BPFI-2':o['bpfi']-2,'BPFI+2':o['bpfi']+2}
for k in range(1,7): others[f'{k}BSF']=k*o['bsf']
for k in range(1,16): others[f'{k}x']=k
for rp in (1730,1797):
  fr=rp/60
  for h in range(1,5):
    f0=h*o['bpfo']*fr; tol=0.01*f0+1
    hits=[(n,round(v*fr-f0,2)) for n,v in others.items() if abs(v*fr-f0)<=tol+0.01*v*fr+1]
    print(rp,h,'xBPFO',round(f0,1),'tol',round(tol,2),hits)
def zs_of(i):
    net=tb.HandNet(float(rpm[i])); x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yy=torch.relu(net.fb(x)); e=net.pool(net.absum(yy)); z=torch.relu(net.fourier(e))
        B,K,_=z.shape; m=nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,net.F); return net.norm(m)[0].numpy()
lines={'BPFO':o['bpfo'],'2BPFO':2*o['bpfo'],'3BPFO':3*o['bpfo'],'BPFO-1':o['bpfo']-1,'BPFO+1':o['bpfo']+1,'BPFO-2':o['bpfo']-2,'BPFO+2':o['bpfo']+2,'3BSF':3*o['bsf'],'9FTF':9*o['ftf']}
for i in range(6):
    zs=zs_of(i); fr=rpm[i]/60
    out=[]
    for n,v in lines.items():
        f0=v*fr; tol=0.01*f0+1; idx=np.abs(tb.FGRID-f0)<=tol
        out.append(f"{n}:{zs[:2,idx].max(1).round(1)}")
    print(i,y[i],' '.join(out))
