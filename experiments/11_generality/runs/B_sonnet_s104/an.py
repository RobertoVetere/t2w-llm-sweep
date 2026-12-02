import numpy as np, torch
from t2w_base import *
d=np.load('cases.npz'); X=d['X']; rpm=d['rpm']; print(d['y'],rpm)
o=fault_orders(); print(o)
from scipy.signal import hilbert, butter, sosfiltfilt
for i in range(6):
    x=X[i]; fr=rpm[i]/60
    print(i,'rms',x.std(),'kurt',((x-x.mean())**4).mean()/x.var()**2)
    for lo,hi in [(1000,3000),(3000,6000),(6000,10000),(10000,16000)]:
        sos=butter(4,[lo,hi],btype='band',fs=FS,output='sos'); y=sosfiltfilt(sos,x)
        e=np.abs(hilbert(y)); e=e-e.mean()
        S=np.abs(np.fft.rfft(e*np.hanning(len(e))));f=np.fft.rfftfreq(len(e),1/FS)
        z=(S-np.median(S[(f>5)&(f<600)]))/S[(f>5)&(f<600)].std()
        top=[(round(f[j]/fr,2)) for j in np.argsort(S*((f>5)&(f<600)))[-5:][::-1]]
        print('  ',lo,hi,'kurt',round(((y)**4).mean()/y.var()**2,1),top)
