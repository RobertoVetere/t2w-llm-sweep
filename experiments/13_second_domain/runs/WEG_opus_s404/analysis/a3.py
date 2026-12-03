import sys; sys.path.insert(0,'/tmp/wsp13/WEG_opus_s404')
import numpy as np, torch, math
import t2w_base as tb
d=np.load('/tmp/wsp13/WEG_opus_s404/cases.npz'); X=torch.tensor(d['X']); y=d['y']
net=tb.Net({'P':1,'rated_slip':0.042}); F=net.features(X); bh=F['bin_hz']; T=F['T']
res=tb.RES_BINS/T
for i in range(6):
    f=float(F['f0'][i]); smax=net.slip_max(f)
    off=torch.arange(int(math.ceil(res/bh)), int(math.floor(2*smax*f/bh))+1)
    L,U=net.pair_db(F,i,off); sc=torch.minimum(L,U+12); j=int(sc.argmax())
    fl=float(net.floor_db(F,i))
    # also top L and top U
    jl=int(L.argmax()); ju=int(U.argmax())
    print(f'case{i} y={y[i]} best off={float(off[j])*bh:.2f} L={float(L[j]):.1f} U={float(U[j]):.1f} score={float(sc[j]):.1f} floor={fl:.1f} | maxL {float(L[jl]):.1f}@{float(off[jl])*bh:.2f} maxU {float(U[ju]):.1f}@{float(off[ju])*bh:.2f}')
