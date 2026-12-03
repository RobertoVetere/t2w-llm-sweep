import numpy as np
from scipy.signal import windows
d=np.load('cases.npz');X=d['X'];N=3200;n=1<<15
w=windows.kaiser(N,9.49,sym=False);fr=np.fft.rfftfreq(n,1/3200)
for i in [0,2,3,5]:
    x=X[i,0].astype(float);x-=x.mean()
    m=np.abs(np.fft.rfft(x*w,n));r=20*np.log10(m/m.max())
    pk=[t for t in range(1,len(r)-1) if r[t]>r[t-1] and r[t]>=r[t+1] and r[t]>-50 and fr[t]<800 and abs(fr[t]-60)>3.5]
    print(i,d['y'][i],[(round(fr[t],1),round(r[t])) for t in pk])
