import numpy as np
d=np.load('/tmp/wsp13/WEG_opus_s402/cases.npz'); X=d['X']
for i in range(6):
    x=X[i,0].astype(float)
    # fit fundamental + harmonics 1..3 by projection at 60 Hz exact (analysis only)
    t=np.arange(3200)/3200
    F=np.fft.rfft(x-x.mean()); 
    k=np.argmax(np.abs(F[10:80]))+10
    Fs=np.zeros_like(F); 
    for h in range(1,26):
        j=h*k; Fs[j-3:j+4]=F[j-3:j+4]
    r=x-x.mean()-np.fft.irfft(Fs,3200)
    print(i,'rms x %.4g resid %.4g ratio %.3f'%(x.std(),r.std(),r.std()/x.std()),'kurt %.2f'%(np.mean(r**4)/r.var()**2),
          'uniq',len(np.unique(x)),'min diff',np.min(np.diff(np.unique(x))),'max|r|/std %.1f'%(np.abs(r).max()/r.std()))
print(X[0,0,:20])
