import numpy as np, torch
from analysis_tools import parts
d=np.load('cases.npz'); X,y,r=d['X'],d['y'],d['rpm']
for i in range(8):
    sc,k=parts(r[i],X[i:i+1])
    xb=X[i]
    print(i,y[i],r[i],'sc',np.round(sc[0],2),'kex',np.round(k[0],2),'rms',round(float(xb.std()),3),'crest',round(float(np.abs(xb).max()/xb.std()),1))
