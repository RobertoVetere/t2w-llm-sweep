import numpy as np, torch, sys, math
sys.path.insert(0,'/tmp/wsp15/IR_opus_s615')
import t2w_base as tb
import importlib
FS=48000; N=192000
rng=np.random.default_rng(0)
def sim(kind, rpm, amp, bg=None, fres=4000, noise=1.0):
    fr=rpm/60; o=tb.fault_orders(); t=np.arange(N)/FS
    x=np.zeros(N)
    if kind!='N':
        f={'IR':o['bpfi'],'B':2*o['bsf'],'OR':o['bpfo']}[kind]*fr
        T=1/f; tk=rng.uniform(0,T); imp=np.zeros(N)
        while tk<N/FS:
            i=int(tk*FS)
            if kind=='IR': a=1+0.8*np.cos(2*np.pi*fr*tk)          # load zone, rotating
            elif kind=='B': a=1+0.8*np.cos(2*np.pi*o['ftf']*fr*tk)
            else: a=1
            imp[i]+=a*(1+0.1*rng.standard_normal())
            tk+=T*(1+0.01*rng.standard_normal())
        tt=np.arange(int(0.01*FS))/FS
        h=np.exp(-tt*fres/10*2*np.pi/ (2*np.pi) *  2*np.pi*0.05)*np.sin(2*np.pi*fres*tt)
        h=np.exp(-2*np.pi*0.05*fres*tt)*np.sin(2*np.pi*fres*tt)
        x=np.convolve(imp,h)[:N]; x=x/np.std(x)*amp
    x=x+noise*rng.standard_normal(N)
    if bg is not None: x=x/noise*np.std(bg)*1.0 if False else x
    return x.astype(np.float32)
