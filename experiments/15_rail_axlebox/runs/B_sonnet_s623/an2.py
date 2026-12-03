import numpy as np, t2w_base as t
from scipy.signal import butter, sosfiltfilt, hilbert
d=np.load('cases.npz'); X=d['X'][:,0]; rpm=d['rpm']; o=t.fault_orders()
for i in range(6):
    fr=rpm[i]/60; r=[]
    for lo,hi in [(3000,6000),(6000,10000),(10000,16000),(16000,22000)]:
        sos=butter(4,[lo,hi],btype='band',fs=48000,output='sos')
        e=np.abs(hilbert(sosfiltfilt(sos,X[i]))); e=e-e.mean()
        n=len(e); S=np.abs(np.fft.rfft(e*np.hanning(n))); f=np.fft.rfftfreq(n,1/48000)
        med=np.median(S[(f>0.5)&(f<12*fr)])
        rr=[]
        for h in (1,2):
            ff=h*o['ftf']*fr; k=(f>ff-max(.03*ff,.25))&(f<ff+max(.03*ff,.25)); rr.append(S[k].max()/med)
        r.append(rr)
    print(i,np.round(r,1).tolist())
