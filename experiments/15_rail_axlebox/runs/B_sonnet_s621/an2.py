import numpy as np, t2w_base as b
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('cases.npz'); X=d['X'][:,0]; fs=48000; fr=500/60; o=b.fault_orders()
for i,(lo,hi) in [(0,(6000,10000)),(0,(1000,3000)),(5,(6000,10000))]:
    sos=butter(4,[lo,hi],btype='band',fs=fs,output='sos')
    e=np.abs(hilbert(sosfiltfilt(sos,X[i]))); e-=e.mean()
    S=np.abs(np.fft.rfft(e*np.hanning(len(e))))/len(e); f=np.fft.rfftfreq(len(e),1/fs)
    med=np.median(S[(f>2)&(f<300)])
    print('case',i,lo,hi)
    idx=np.where((f>1)&(f<110)&(S>3.5*med))[0]
    print(' '.join('%.2fHz(%.2fo,%.1fftf):%.1f'%(f[k],f[k]/fr,f[k]/fr/o['ftf'],S[k]/med) for k in idx))
