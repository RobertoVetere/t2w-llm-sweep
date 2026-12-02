import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X=d['X'];rpm=d['rpm']
o=fault_orders()
for i in range(6):
    net=HandNet(float(rpm[i])); fr=rpm[i]/60
    x=torch.tensor(X[i])[None,None]
    with torch.no_grad():
        e=net.pool(net.absum(torch.relu(net.fb(x))))
        z=torch.relu(net.fourier(e)); K=z.shape[1]
        m=torch.nn.functional.max_pool1d(z.view(K,1,-1),NPH,NPH).view(K,-1).numpy()
    print(i, 'fr %.2f bpfi %.1f'%(fr,o['bpfi']*fr))
    for k in range(K):
        s=m[k]; med=np.median(s)
        def at(f):
            j=np.abs(FGRID-f).argmin(); return s[j-1:j+2].max()/med
        f0=o['bpfi']*fr
        print('  ',BANDS[k],'med %.2e'%med,'BPFI %.1f 2x %.1f -fr %.1f +fr %.1f 2fr-side %.1f/%.1f'%(at(f0),at(2*f0),at(f0-fr),at(f0+fr),at(f0-2*fr),at(f0+2*fr)))
