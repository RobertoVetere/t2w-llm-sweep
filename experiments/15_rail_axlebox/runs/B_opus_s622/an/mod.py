import numpy as np, scipy.signal as ss
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); fr=500/60
x=X[0]
for (lo,hi),f0 in [((6000,10000),51.4),((2000,6000),45.0),((1000,2000),45.0)]:
    b,a=ss.butter(4,[lo,hi],'bandpass',fs=48000); y=ss.filtfilt(b,a,x)
    e=np.abs(ss.hilbert(y)); e=ss.decimate(ss.decimate(e,8),4)  # 1500 Hz
    fs2=1500
    bw=6
    b2,a2=ss.butter(2,[f0-bw,f0+bw],'bandpass',fs=fs2); c=ss.filtfilt(b2,a2,e-e.mean())
    am=np.abs(ss.hilbert(c))
    am=ss.decimate(am,15) # 100 Hz
    A=np.abs(np.fft.rfft((am-am.mean())*np.hanning(len(am)))); fa=np.fft.rfftfreq(len(am),0.01)
    med=np.median(A[(fa>0.2)&(fa<20)])
    idx=np.argsort(A[(fa>0.2)&(fa<20)])[::-1][:6]; ff=fa[(fa>0.2)&(fa<20)]
    print(lo,hi,f0,'AM depth std/mean %.2f'%(am.std()/am.mean()),'AM peaks',[(round(ff[j],2),round(A[(fa>0.2)&(fa<20)][j]/med,1)) for j in idx])
    print('   am over time(0.1s):',np.round(am[::10]/am.mean(),1)[:40])
