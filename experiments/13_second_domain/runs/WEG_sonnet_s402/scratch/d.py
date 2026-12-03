import numpy as np
from scipy.signal import windows
from scipy.ndimage import maximum_filter1d
d=np.load('cases.npz');X=d['X'];N=3200;n=1<<15
w=windows.kaiser(N,9.49,sym=False);fr=np.fft.rfftfreq(n,1/3200);bh=fr[1]
for i in range(6):
    x=X[i,0].astype(float);x-=x.mean()
    m=np.abs(np.fft.rfft(x*w,n));r=20*np.log10(m/m.max())
    k0=np.argmax(m);p=maximum_filter1d(r,2*int(0.25/bh)+1)
    o=np.arange(int(3.7/bh),int(7.56/bh)+1)
    L=p[k0-o];U=p[k0+o]
    print(i,d['y'][i],'L',round(L.max(),1),round(o[L.argmax()]*bh,2),'U',round(U.max(),1),round(o[U.argmax()]*bh,2),'floor',round(np.median(r[1:2*k0]),1))
