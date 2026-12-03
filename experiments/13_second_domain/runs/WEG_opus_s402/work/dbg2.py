import numpy as np, torch, math, sys
sys.path.insert(0,'.')
import t2w_base as m
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=m.Net({'P':1,'rated_slip':0.042}); f=net.features(X)
bh=f['bin_hz']
for i in range(6):
    off=torch.arange(int(math.ceil(3.0/bh)), int(10/bh), int(0.25/bh))
    L,U=net.pair_db(f,i,off)
    print(i, ' '.join(f'{o*bh:.2f}:{l:.0f}/{u:.0f}' for o,l,u in zip(off.tolist(),L.tolist(),U.tolist())))
