import numpy as np, sys
sys.path.insert(0,'.')
from t2w_base import *
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
edges=[0,200,500,1000,2000,3000,4000,5000,6000,8000,10000,16000,24000]
print("edges",edges)
for i in range(8):
    x=X[i]-X[i].mean()
    S=np.abs(np.fft.rfft(x*np.hanning(len(x))))**2; f=np.fft.rfftfreq(len(x),1/FS)
    tot=S.sum()
    e=[S[(f>=a)&(f<b)].sum()/tot for a,b in zip(edges[:-1],edges[1:])]
    # velocity rms 10-1000Hz in mm/s assuming g
    A=np.fft.rfft(x)*9.81; m=(f>=10)&(f<=1000); V=np.zeros_like(A); V[m]=A[m]/(2j*np.pi*f[m])
    v=np.fft.irfft(V,len(x)); 
    cf=np.abs(x).max()/x.std()
    print(i,y[i],f"rms={x.std():.3f} vrms={v.std()*1000:.2f}mm/s cf={cf:.1f}"," ".join(f"{q*100:5.1f}" for q in e))
