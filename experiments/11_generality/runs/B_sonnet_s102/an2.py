import numpy as np
d=np.load('cases.npz');X=d['X']
f=np.fft.rfftfreq(24000,1/48000)
for i in range(6):
    S=np.abs(np.fft.rfft(X[i]*np.hanning(24000)))**2/24000
    r=[]
    for lo,hi in [(0,500),(500,1000),(1000,3000),(3000,6000),(6000,10000),(10000,16000),(16000,22000)]:
        m=(f>=lo)&(f<hi);r.append('%.2e'%S[m].mean())
    print(i,' '.join(r))
