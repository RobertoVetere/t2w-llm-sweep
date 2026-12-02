import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X=d['X'];y=d['y'];rpm=d['rpm']
print(y,rpm)
o=fault_orders()
for i in range(6):
    net=HandNet(float(rpm[i])); fr=rpm[i]/60
    x=torch.tensor(X[i])[None,None]
    with torch.no_grad():
        e=net.pool(net.absum(torch.relu(net.fb(x))))
        z=torch.relu(net.fourier(e)); B,K,_=z.shape
        m=torch.nn.functional.max_pool1d(z.view(K,1,-1),NPH,NPH).view(1,K,-1)
        zs=net.norm(m)[0].numpy()
    print(i,y[i],'rms',X[i].std(),'kurt',((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    for k in range(K):
        s=zs[k]
        def at(f): 
            j=np.abs(FGRID-f).argmin(); return s[max(0,j-1):j+2].max()
        print(' band',BANDS[k],'BPFI %.1f 2BPFI %.1f 3BPFI %.1f 1x %.1f 2x %.1f BPFO %.1f BSF %.1f'%(at(o['bpfi']*fr),at(2*o['bpfi']*fr),at(3*o['bpfi']*fr),at(fr),at(2*fr),at(o['bpfo']*fr),at(o['bsf']*fr)), 'top',FGRID[np.argsort(-s)[:5]])
