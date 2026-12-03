import numpy as np, t2w_base as t
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz');X=d['X'][:,0];rpm=d['rpm']
o=t.fault_orders();fs=48000;fr=rpm[0]/60
sos=butter(4,(6000,10000),btype='band',fs=fs,output='sos')
e=np.abs(hilbert(sosfiltfilt(sos,X[0])))[::16];e=e-e.mean();n=len(e)
N=n*8;S=np.abs(np.fft.rfft(e*np.hanning(n),N));f=np.fft.rfftfreq(N,16/fs)
for lo,hi in [(48,55),(100,106)]:
    m=(f>lo)&(f<hi)
    for j in np.where(m)[0][::4]: print(f"{f[j]:.2f} {S[j]*1e4:.2f}",end=' | ')
    print()
