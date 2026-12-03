import numpy as np, scipy.signal as ss
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); y=d['y']; rpm=d['rpm']
o=tb.fault_orders(); print(o)
fs=48000
for i in range(6):
    x=X[i]; fr=rpm[i]/60
    print('case',i,y[i],rpm[i],'rms',x.std(), 'kurt', ((x-x.mean())**4).mean()/x.var()**2)
    # PSD bands
    f,P=ss.welch(x,fs,nperseg=4096)
    bands=[(0,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000),(12000,16000),(16000,24000)]
    print('  psd', ['%.2e'%P[(f>=a)&(f<b)].sum() for a,b in bands])
    for lo,hi in [(500,2000),(2000,6000),(6000,12000),(12000,20000)]:
        b,a=ss.butter(4,[lo,hi],'band',fs=fs); e=np.abs(ss.hilbert(ss.filtfilt(b,a,x)))
        k=((e**2)**2).mean() # 
        xb=ss.filtfilt(b,a,x); kb=(xb**4).mean()/xb.var()**2
        e=e-e.mean(); E=np.abs(np.fft.rfft(e*np.hanning(len(e)))); fe=np.fft.rfftfreq(len(e),1/fs)
        med=np.median(E[(fe>0.2*fr)&(fe<12*fr)])
        def at(order,tol=0.02):
            m=(fe>=order*fr*(1-tol)-0.25)&(fe<=order*fr*(1+tol)+0.25); return E[m].max()/med
        print('  band',lo,hi,'kurt %.2f'%kb, ' '.join('%s=%.1f'%(n,at(v)) for n,v in [('ftf',o['ftf']),('2ftf',2*o['ftf']),('1x',1),('bsf',o['bsf']),('2bsf',2*o['bsf']),('2bsf-ftf',2*o['bsf']-o['ftf']),('2bsf+ftf',2*o['bsf']+o['ftf']),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('bpfi',o['bpfi']),('4bsf',4*o['bsf'])]))
