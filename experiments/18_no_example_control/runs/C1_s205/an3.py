import numpy as np, sys
sys.path.insert(0,'.'); import t2w_base as tb
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders()
for i in [0,1,3,5]:
    x=X[i].astype(float); fr=rpm[i]/60
    for lo,hi in [(2000,4000),(2500,3500)]:
        sos=butter(4,[lo,hi],'bandpass',fs=48000,output='sos')
        e=np.abs(hilbert(sosfiltfilt(sos,x)));
        print(i,lo,hi,'env cv',e.std()/e.mean())
        e=e-e.mean()
        N=48000*8
        S=np.abs(np.fft.rfft(e*np.hanning(len(e)),n=N)); f=np.fft.rfftfreq(N,1/48000)
        m=(f>5)&(f<600); z=(S-S[m].mean())/S[m].std()
        orders=f/fr
        # print strongest peaks in order units, distinct
        idx=np.where(m)[0]; zz=z[idx]
        peaks=[k for k in range(1,len(zz)-1) if zz[k]>zz[k-1] and zz[k]>=zz[k+1] and zz[k]>2.5]
        peaks=sorted(peaks,key=lambda k:-zz[k])[:12]
        print('   ',[(round(orders[idx[k]],3),round(zz[k],1)) for k in peaks])
