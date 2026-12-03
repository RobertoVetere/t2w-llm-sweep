import numpy as np, scipy.signal as ss, sys
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
fs=48000; o=tb.fault_orders(); fr=500/60
print(o)
bands=[(1000,3000),(2000,6000),(3000,6000),(6000,10000),(10000,16000),(16000,22000),(2000,15000)]
def envspec(e,fe):
    e=e-e.mean(); w=np.hanning(len(e)); S=np.abs(np.fft.rfft(e*w)); f=np.fft.rfftfreq(len(e),1/fe); return f,S
for clip in [False,True]:
  print('clip',clip)
  for (a,b) in bands:
    row=[]
    for i,x in enumerate(X):
        so=ss.sosfiltfilt(ss.butter(4,[a,b],'bp',fs=fs,output='sos'),x)
        e=np.abs(so)
        if clip:
            m=np.median(e); e=np.minimum(e, 6*m)
        e=e.reshape(-1,32).mean(1)
        f,S=envspec(e,1500)
        sel=(f>0.2*fr)&(f<12*fr*2)
        med=np.median(S[sel]); 
        vals=[]
        for k in [1,2,3]:
            f0=k*o['bpfo']*fr; m=np.abs(f-f0)<=0.01*f0+0.5
            vals.append(S[m].max()/med)
        row.append('/'.join(f'{v:.1f}' for v in vals))
    print((a,b),row)
