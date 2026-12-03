import numpy as np, torch, t2w_base as t
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('cases.npz'); X=d['X'][:,0]; rpm=d['rpm']
o=t.fault_orders(); print(o)
for i in range(6):
    fr=rpm[i]/60
    x=X[i]
    print(i, x.std(), np.abs(x).max()/x.std())
    for lo,hi in [(1000,3000),(3000,6000),(6000,10000),(10000,16000)]:
        sos=butter(4,[lo,hi],btype='band',fs=48000,output='sos')
        e=np.abs(hilbert(sosfiltfilt(sos,x))); e=e-e.mean()
        n=len(e); S=np.abs(np.fft.rfft(e*np.hanning(n)))/n; f=np.fft.rfftfreq(n,1/48000)
        med=np.median(S[(f>1)&(f<300)])
        out=[]
        for name,m in [('ftf',o['ftf']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('1x',1),('bpfo',o['bpfo']),('bpfi',o['bpfi'])]:
            ff=m*fr; k=(f>ff*0.97)&(f<ff*1.03)
            out.append('%s %.1f'%(name,S[k].max()/med))
        print('  ',lo,hi,' '.join(out))
