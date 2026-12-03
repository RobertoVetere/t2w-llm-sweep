import numpy as np, t2w_base as t
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz');X=d['X'][:,0];rpm=d['rpm']
o=t.fault_orders();fs=48000;fr=rpm[0]/60
sos=butter(4,(6000,10000),btype='band',fs=fs,output='sos')
for i in (0,1):
    e=np.abs(hilbert(sosfiltfilt(sos,X[i])));dec=16;e=e[::dec];e=e-e.mean();n=len(e);tt=np.arange(n)*dec/fs
    for name,fb in [('bpfo',o['bpfo']*fr),('2bpfo',2*o['bpfo']*fr)]:
        z=e*np.exp(-2j*np.pi*fb*tt);L=int(0.25*fs/dec)
        a=np.abs(z[:n//L*L].reshape(-1,L).mean(1))
        print(i,name,np.round(a*1e4,1))
    print(' rms env/seg',np.round(np.array([e[k:k+L].std() for k in range(0,n-L+1,L)])*1e3,1))
