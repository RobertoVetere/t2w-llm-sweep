import numpy as np
from scipy.signal import welch
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
f,P=welch(X,fs=48000,nperseg=2048)
Pn=P[1:].mean(0)
edges=[0,100,200,300,500,800,1000,1500,2000,2500,3000,3500,4000,5000,6000,8000,10000,16000,24000]
for a,b in zip(edges[:-1],edges[1:]):
    m=(f>=a)&(f<b)
    print(f'{a:5d}-{b:5d}  B/N power ratio {P[0,m].sum()/Pn[m].sum():7.2f}  N spread {P[1:,m].sum(1).std()/P[1:,m].sum(1).mean():.2f}  Bfrac {P[0,m].sum()/P[0].sum():.3f} Nfrac {Pn[m].sum()/Pn.sum():.3f}')
