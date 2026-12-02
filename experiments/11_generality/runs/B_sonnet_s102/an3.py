import numpy as np, t2w_base as T
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz');X=d['X'];rpm=d['rpm'];o=T.fault_orders()
x=X[0];fr=rpm[0]/60
f=np.fft.rfftfreq(24000,1/48000);S=np.abs(np.fft.rfft(x*np.hanning(24000)))**2
for lo in range(0,8000,500):
    m=(f>=lo)&(f<lo+500);print(lo,'%.2e'%S[m].mean(),'%.2e'%(np.abs(np.fft.rfft(X[1]*np.hanning(24000)))**2)[m].mean())
sos=butter(4,[1000,3000],btype='band',fs=48000,output='sos')
e=np.abs(hilbert(sosfiltfilt(sos,x)));e-=e.mean()
E=np.abs(np.fft.rfft(e*np.hanning(len(e))));ff=np.fft.rfftfreq(len(e),1/48000)
m=(ff>5)&(ff<300);idx=np.argsort(E*m)[::-1][:15]
z=(E-E[m].mean())/E[m].std()
for j in sorted(idx):print('%.1f Hz order %.3f z %.1f'%(ff[j],ff[j]/fr,z[j]))
