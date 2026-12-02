import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders(); print(o, y, rpm)
for i in range(6):
    net=tb.HandNet(float(rpm[i])); fr=rpm[i]/60
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        yb=torch.relu(net.fb(x)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(1,5,-1); zs=net.norm(m)[0].numpy()
    print('case',i,'y',y[i])
    for k in range(5):
        def pk(f):
            idx=np.where(np.abs(tb.FGRID-f)<=0.01*f+1)[0]; return zs[k,idx].max() if len(idx) else np.nan
        top=np.argsort(zs[k])[::-1][:5]
        print(' band',k,'BPFI %.1f 2BPFI %.1f 3BPFI %.1f BPFI-fr %.1f BPFI+fr %.1f 2BPFI-fr %.1f 2BPFI+fr %.1f fr %.1f'%tuple(pk(m*fr) for m in [o['bpfi'],2*o['bpfi'],3*o['bpfi'],o['bpfi']-1,o['bpfi']+1,2*o['bpfi']-1,2*o['bpfi']+1,1]),
              'top',[(tb.FGRID[t], round(float(zs[k,t]),1), round(tb.FGRID[t]/fr,2)) for t in top])
