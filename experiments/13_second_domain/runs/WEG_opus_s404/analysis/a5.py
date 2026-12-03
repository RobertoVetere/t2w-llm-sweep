import sys; sys.path.insert(0,'/tmp/wsp13/WEG_opus_s404')
import numpy as np, torch
import iter1 as it
d=np.load('/tmp/wsp13/WEG_opus_s404/cases.npz'); X=torch.tensor(d['X']); y=d['y']
net=it.Net({'P':1,'rated_slip':0.042}); print(net(X)); F=net.features(X); bh=F['bin_hz']
for i in range(6):
    f=float(F['f0'][i]); p=F['pooled_db'][i]; fl=float(net.floor_db(F,i))
    def at(hz): return float(p[int(round(hz/bh))])
    # for the offsets of the best lower line, look at 1-4s, 3-2s companions
    s_list=[0.053,0.058,0.0603]
    print(i,y[i],f'floor {fl:.1f}',' '.join(f's={s}: 1-2s {at((1-2*s)*f):.1f} 1+2s {at((1+2*s)*f):.1f} 1-4s {at((1-4*s)*f):.1f} 3-2s {at((3-2*s)*f):.1f} 5-4s {at((5-4*s)*f):.1f}' for s in s_list[2:]))
