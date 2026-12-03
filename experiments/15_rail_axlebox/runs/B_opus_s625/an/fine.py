import numpy as np, scipy.signal as ss, sys
sys.path.insert(0,'.')
import t2w_base as b
d=np.load('cases.npz'); X=d['X'][:,0]; rpm=d['rpm']
o=b.fault_orders(); fs=48000
lo,hi=[float(v) for v in sys.argv[1:3]]
sos=ss.butter(4,[lo,hi],'bp',fs=fs,output='sos')
for i in [int(c) for c in sys.argv[3].split(',')]:
    fr=rpm[i]/60
    e=np.abs(ss.hilbert(ss.sosfiltfilt(sos,X[i]))); e-=e.mean()
    N=len(e)*4
    E=np.abs(np.fft.rfft(e*np.hanning(len(e)),N)); f=np.fft.rfftfreq(N,1/fs)
    m=(f>0.2*fr)&(f<14*fr); med=np.median(E[m])
    pk,_=ss.find_peaks(E*m,distance=3)
    pk=pk[np.argsort(-E[pk])][:15]
    print(i,'; '.join(f'{f[p]:.2f}Hz {f[p]/fr:.3f}x {E[p]/med:.1f}' for p in sorted(pk)))
