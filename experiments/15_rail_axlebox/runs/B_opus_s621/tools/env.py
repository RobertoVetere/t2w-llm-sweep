import numpy as np, sys
sys.path.insert(0,'/tmp/wsp15/B_opus_s621')
import t2w_base as t
from scipy.signal import butter,sosfiltfilt
d=np.load('/tmp/wsp15/B_opus_s621/cases.npz'); X=d['X'][:,0].astype(float)
o=t.fault_orders(); fr=500/60
bands=t.BANDS
def envspec(x,lo,hi):
    sos=butter(4,[lo,hi],'bandpass',fs=48000,output='sos'); y=np.abs(sosfiltfilt(sos,x))
    e=y.reshape(-1,32).mean(1); e=e-e.mean(); e*=np.hanning(len(e))
    n=len(e)*4
    S=np.abs(np.fft.rfft(e,n)); f=np.fft.rfftfreq(n,32/48000)
    return f,S
targets={'ftf':o['ftf'],'1x':1,'bsf':o['bsf'],'2bsf':2*o['bsf'],'bpfo':o['bpfo'],'bpfi':o['bpfi'],'4bsf':4*o['bsf'],'2bpfo':2*o['bpfo']}
for i in range(6):
    print('case',i)
    for lo,hi in bands:
        f,S=envspec(X[i],lo,hi)
        m=(f>2)&(f<120); med=np.median(S[m])
        row=[]
        for k,v in targets.items():
            f0=v*fr; w=np.abs(f-f0)<=0.01*f0+0.3
            row.append('%s %.1f'%(k,S[w].max()/med))
        print('  %5d-%5d'%(lo,hi),' | '.join(row))
