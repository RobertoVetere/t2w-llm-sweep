import numpy as np, sys
sys.path.insert(0,'/tmp/wsp15/OR_opus_s603')
import t2w_base as tb
from scipy.signal import butter, sosfiltfilt, hilbert, welch
d=np.load('/tmp/wsp15/OR_opus_s603/cases.npz'); X=d['X'][:,0].astype(float); y=d['y']; rpm=d['rpm']
print(y,rpm, X.std(1), np.abs(X).max(1), (((X-X.mean(1,keepdims=1))**4).mean(1)/X.var(1)**2))
o=tb.fault_orders(); print(o)
fs=48000
for i in range(6):
    f,P=welch(X[i],fs,nperseg=4096)
    bands=[(f>=a)&(f<b) for a,b in [(0,500),(500,1000),(1000,3000),(3000,6000),(6000,10000),(10000,16000),(16000,24000)]]
    print(i, ['%.2e'%P[m].sum() for m in bands])
fr=rpm[0]/60
for lo,hi in [(500,2000),(1000,3000),(2000,15000),(3000,6000),(6000,10000),(10000,16000),(16000,22000)]:
    sos=butter(4,[lo,hi],'band',fs=fs,output='sos')
    out=[]
    for i in range(6):
        e=np.abs(hilbert(sosfiltfilt(sos,X[i]))); 
        ku=((e**2).mean()/ (e.mean()**2))
        e=e-e.mean(); S=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fq=np.fft.rfftfreq(len(e),1/fs)
        m=(fq>2)&(fq<200); med=np.median(S[m])
        def pk(f0):
            j=np.abs(fq-f0)<=0.01*f0+0.3; return S[j].max()/med
        out.append('%d: OR %.1f %.1f %.1f IR %.1f %.1f B %.1f %.1f' %(i,pk(o['bpfo']*fr),pk(2*o['bpfo']*fr),pk(3*o['bpfo']*fr),pk(o['bpfi']*fr),pk(2*o['bpfi']*fr),pk(2*o['bsf']*fr),pk(o['bsf']*fr)))
    print(lo,hi); print('\n'.join(out))
