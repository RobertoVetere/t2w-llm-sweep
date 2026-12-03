import numpy as np, scipy.signal as ss, sys
from scipy.ndimage import median_filter
sys.path.insert(0,'/tmp/wsp15/B_opus_s623'); import t2w_base as b
d=np.load('/tmp/wsp15/B_opus_s623/cases.npz'); X=d['X']; FS=48000
o=b.fault_orders(); fr=500/60
bands=b.BANDS
comps={'ftf':o['ftf'],'2ftf':2*o['ftf'],'bsf':o['bsf'],'2bsf':2*o['bsf'],'4bsf':4*o['bsf'],'2bsf-f':2*o['bsf']-o['ftf'],'2bsf+f':2*o['bsf']+o['ftf'],
 '4bsf-f':4*o['bsf']-o['ftf'],'4bsf+f':4*o['bsf']+o['ftf'],'bpfo':o['bpfo'],'2bpfo':2*o['bpfo'],'bpfi':o['bpfi'],'3bpfi':3*o['bpfi'],'bpfi-1':o['bpfi']-1,'bpfi+1':o['bpfi']+1}
print(' '*12+' '.join('%6s'%k for k in comps))
for i in range(6):
    x=X[i,0].astype(float)
    for lo,hi in bands:
        h=b.bandpass(lo,hi); y=np.convolve(x,h,'valid'); e=np.abs(y)
        e=e[:len(e)//32*32].reshape(-1,32).mean(1); e=e-e.mean()
        E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fe=np.fft.rfftfreq(len(e),32/FS); df=fe[1]
        bg=median_filter(E,size=int(round(4*fr/df))|1,mode='nearest')  # local median over +-2 orders... 
        R=E/bg
        out=[]
        for k,v in comps.items():
            f0=v*fr; m=np.abs(fe-f0)<=0.01*f0+df
            out.append(R[m].max())
        print('c%d %5d-%5d'%(i,lo,hi)+' '.join('%6.1f'%v for v in out))
