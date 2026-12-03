import numpy as np, torch, math, importlib
import t2w_base as tb, iter1
rng=np.random.default_rng(0); fs=48000; N=192000; t=np.arange(N)/fs
def imp_train(fd, fmod=None, depth=0.0, fres=4000, amp=1.0, slip=0.01):
    s=np.zeros(N); tk=0.0
    while tk<N/fs:
        i=int(tk*fs)
        a=amp*(1+depth*np.cos(2*np.pi*fmod*tk)) if fmod else amp
        L=min(400,N-i); tt=np.arange(L)/fs
        s[i:i+L]+=a*np.exp(-tt*800)*np.sin(2*np.pi*fres*tt)
        tk+=1/fd*(1+slip*rng.standard_normal())
    return s
def run(geom, rpm, cls, amp):
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geom; importlib.reload(iter1)
    o=tb.fault_orders(); fr=rpm/60
    bg=rng.standard_normal(N)*0.004
    if cls=='IR': s=imp_train(o['bpfi']*fr, fr, 0.8, amp=amp)
    elif cls=='B': s=imp_train(2*o['bsf']*fr, o['ftf']*fr, 0.8, amp=amp)
    elif cls=='OR': s=imp_train(o['bpfo']*fr, amp=amp)
    else: s=0
    x=torch.tensor((bg+s)[None,None],dtype=torch.float32)
    with torch.no_grad(): out=iter1.Net(rpm)(x)[0].numpy()
    return out.argmax(), out.round(2)
geoms={'FAG22205':(15,0.17944,1.0,math.radians(12.3)),'SKF6205':(9,0.3126,1.537,0.0),'NU-cyl':(14,0.22,1.0,0.0)}
for g,v in geoms.items():
    for rpm in (200,500,1000,2000):
        res=[]
        for cls in ['N','IR','B','OR']:
            for amp in (0.01,0.03):
                p,o=run(v,rpm,cls,amp); res.append(f"{cls}{amp}->{'NIBO'[p]}")
                if cls=='N': break
        print(g,rpm,' '.join(res))
