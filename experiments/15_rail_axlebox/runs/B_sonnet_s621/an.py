import numpy as np, torch, t2w_base as b
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('cases.npz'); X=d['X'][:,0]; rpm=d['rpm']; fs=48000
o=b.fault_orders(); print(o, rpm)
for i in range(6):
    fr=rpm[i]/60
    print('case',i,'rms',X[i].std(), 'kurt',((X[i]-X[i].mean())**4).mean()/X[i].var()**2)
    for lo,hi in [(1000,3000),(3000,6000),(6000,10000),(10000,16000)]:
        sos=butter(4,[lo,hi],btype='band',fs=fs,output='sos')
        e=np.abs(hilbert(sosfiltfilt(sos,X[i]))); e=e-e.mean()
        S=np.abs(np.fft.rfft(e*np.hanning(len(e))))/len(e); f=np.fft.rfftfreq(len(e),1/fs)
        m=(f>2)&(f<300); med=np.median(S[m])
        def pk(order,w=0.03):
            f0=order*fr; s=(f>f0*(1-w))&(f<f0*(1+w)); return S[s].max()/med
        print(' band',lo,hi,'env rms/mean %.2f'%(e.std()/np.abs(hilbert(sosfiltfilt(sos,X[i]))).mean()),
          ' '.join('%s %.1f'%(k,pk(v)) for k,v in [('ftf',o['ftf']),('2ftf',2*o['ftf']),('1x',1),('bsf',o['bsf']),('2bsf',2*o['bsf']),('4bsf',4*o['bsf']),('bpfo',o['bpfo']),('2bpfo',2*o['bpfo']),('bpfi',o['bpfi'])]))
