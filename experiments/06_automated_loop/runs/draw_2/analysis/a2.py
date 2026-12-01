import numpy as np, sys
sys.path.insert(0,'.')
from t2w_base import fault_orders, bandpass, BANDS
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=fault_orders()
names={'BPFO':o['bpfo'],'BPFI':o['bpfi'],'BSF':o['bsf'],'2BSF':2*o['bsf'],'FTF':o['ftf'],'2BPFI':2*o['bpfi'],'2BPFO':2*o['bpfo']}
def lab(order):
    best=min(names.items(),key=lambda kv:abs(kv[1]-order))
    # also integer
    s=''
    for k,v in names.items():
        for sb in [-2,-1,0,1,2]:
            if abs(v+sb-order)<0.04: s+=f'{k}{sb:+d} '
        for sb in [-1,1]:
            if abs(v+sb*o['ftf']-order)<0.03: s+=f'{k}{sb:+d}ftf '
    if abs(order-round(order))<0.03: s+=f'{round(order)}x'
    return s
for i in [int(a) for a in sys.argv[1:]]:
    fr=rpm[i]/60
    print('=== case',i,'class',y[i],'rpm',rpm[i])
    for (lo,hi) in BANDS[:3]:
        h=bandpass(lo,hi); b=np.convolve(X[i],h,'valid')
        env=np.abs(b); env-=env.mean()
        w=np.hanning(len(env)); S=np.abs(np.fft.rfft(env*w,8*len(env)))
        f=np.fft.rfftfreq(8*len(env),1/48000)
        m=(f>5)&(f<600); Sm=S[m]; fm=f[m]; z=(Sm-Sm.mean())/Sm.std()
        # local maxima
        pk=np.where((z[1:-1]>z[:-2])&(z[1:-1]>=z[2:]))[0]+1
        pk=pk[np.argsort(-z[pk])][:10]
        print(f' band {lo}-{hi}:',' | '.join(f'{fm[p]/fr:.3f}x z{z[p]:.1f} {lab(fm[p]/fr)}' for p in pk))
