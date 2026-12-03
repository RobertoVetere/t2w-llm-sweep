import numpy as np, t2w_base as t
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz');X=d['X'][:,0];rpm=d['rpm']
o=t.fault_orders();fs=48000;fr=rpm[0]/60
sos=butter(4,(6000,10000),btype='band',fs=fs,output='sos')
for i in (0,1,2):
    e=np.abs(hilbert(sosfiltfilt(sos,X[i])));dec=16;e=e[::dec];e=e-e.mean();n=len(e);tt=np.arange(n)*dec/fs
    fb=o['bpfo']*fr
    z=e*np.exp(-2j*np.pi*fb*tt)
    from scipy.signal import butter as b2
    s2=b2(4,6,fs=fs/dec,output='sos');a=sosfiltfilt(s2,z.real)+1j*sosfiltfilt(s2,z.imag)
    m=np.abs(a);m=m-m.mean()
    S=np.abs(np.fft.rfft(m*np.hanning(n)))/n;f=np.fft.rfftfreq(n,dec/fs)
    print(i,'mean mag',np.abs(a).mean(),'CV',np.abs(a).std()/np.abs(a).mean())
    mm=(f>0.5)&(f<20);idx=np.where(mm)[0];top=idx[np.argsort(S[idx])[::-1][:6]]
    print(' mod peaks',[(round(f[j],2),round(f[j]/fr,3),round(S[j]/np.median(S[mm]),1)) for j in top])
    # amplitude over 1 s segments
    seg=np.abs(a)[:n//8*8].reshape(8,-1).mean(1);print(' seg amp',np.round(seg,3))
