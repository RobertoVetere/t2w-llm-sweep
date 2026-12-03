import numpy as np
from scipy.signal import windows
d=np.load('cases.npz');X=d['X'];N=3200;n=1<<15
w=windows.kaiser(N,9.49,sym=False);fr=np.fft.rfftfreq(n,1/3200);bh=fr[1]
for i in range(6):
    x=X[i,0].astype(float);x-=x.mean()
    m=np.abs(np.fft.rfft(x*w,n));r=20*np.log10(m/m.max())
    k0=np.argmax(m);f=fr[k0]
    pk=int(0.25/bh)
    from scipy.ndimage import maximum_filter1d
    p=maximum_filter1d(r,2*pk+1)
    res=[]
    for off in range(int(3.7/bh),int(8.5/bh)):
        L=p[k0-off];U=p[k0+off];res.append((round(min(L,U),1),round(off*bh,2),round(L,1),round(U,1)))
    res.sort(reverse=True)
    print(i,d['y'][i],f,res[:3], 'floor',np.median(r[1:2*k0]))
