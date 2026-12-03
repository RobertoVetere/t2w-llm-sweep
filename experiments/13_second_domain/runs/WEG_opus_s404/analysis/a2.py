import sys; sys.path.insert(0,'/tmp/wsp13/WEG_opus_s404')
import numpy as np, torch, math
import t2w_base as tb
d=np.load('/tmp/wsp13/WEG_opus_s404/cases.npz'); X=torch.tensor(d['X']); y=d['y']; load=d['load']
net=tb.Net({'P':1,'rated_slip':0.042}); F=net.features(X); bh=F['bin_hz']
for i in range(6):
    f=float(F['f0'][i]); k0=int(F['k0'][i]); r=F['rel_db'][i].numpy()
    pk=[k for k in range(5,int(700/bh)) if r[k]>r[k-1] and r[k]>=r[k+1] and r[k]>-42]
    print(f'case {i} y={y[i]} load={load[i]}')
    print('  ',' '.join(f'{k*bh:.2f}({k*bh/f:.3f}):{r[k]:.0f}' for k in pk))
