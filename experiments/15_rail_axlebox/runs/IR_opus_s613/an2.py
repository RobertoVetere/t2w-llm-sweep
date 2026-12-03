import numpy as np, t2w_base as tb
from scipy.signal import firwin, filtfilt, hilbert, lfilter
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders(); fs=48000
bands=[(500,2000),(1000,3000),(2000,6000),(3000,6000),(6000,10000),(10000,16000),(4000,12000),(16000,22000)]
for i in range(6):
    s=X[i,0].astype(float); fr=rpm[i]/60
    print('case',i,y[i])
    for lo,hi in bands:
        h=firwin(511,[lo,hi],pass_zero=False,fs=fs)
        e=np.abs(hilbert(lfilter(h,1,s)))
        e=e[::32]; e=e-e.mean(); fe=fs/32
        E=np.abs(np.fft.rfft(e*np.hanning(len(e))))
        f=np.fft.rfftfreq(len(e),1/fe)
        sel=(f>0.2*fr)&(f<25*fr); med=np.median(E[sel])
        def at(order):
            k=np.abs(f-order*fr)<=0.01*order*fr+0.3
            return E[k].max()/med
        r={n:at(v) for n,v in [('1x',1),('2x',2),('ftf',o['ftf']),('bpfi',o['bpfi']),('bpfi-1',o['bpfi']-1),('bpfi+1',o['bpfi']+1),('2bpfi',2*o['bpfi']),('3bpfi',3*o['bpfi']),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf'])]}
        print(f'  {lo}-{hi}', ' '.join(f'{k}:{v:.1f}' for k,v in r.items()))
