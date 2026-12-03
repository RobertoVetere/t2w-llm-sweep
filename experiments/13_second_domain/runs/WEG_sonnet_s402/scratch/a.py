import numpy as np
from scipy.signal import windows
d=np.load('cases.npz');X=d['X'];N=3200;n=1<<15
w=windows.kaiser(N,9.49,sym=False);fr=np.fft.rfftfreq(n,1/3200)
for i in range(6):
    x=X[i,0].astype(float);x-=x.mean()
    m=np.abs(np.fft.rfft(x*w,n));r=20*np.log10(m/m.max())
    out=[]
    for off in [2.4,4.76,7.1,9.5]:
        for sg in (-1,1):
            s=(abs(fr-(60+sg*off))<0.4);out.append(round(r[s].max(),1))
    print(i,d['y'][i],d['load'][i],out)
