import numpy as np, torch
from scipy.stats import kurtosis
from t2w_base import *
d=np.load('cases.npz');X,y,rpm=d['X'],d['y'],d['rpm']
o=fault_orders()
for i in range(6):
    x=X[i]; fr=rpm[i]/60
    print(i,y[i],'kurt raw',round(kurtosis(x),2),'rms',round(x.std(),3))
    x_=torch.tensor(x)[None,None]
    n=HandNet(float(rpm[i]))
    with torch.no_grad():
        e=n.pool(n.absum(torch.relu(n.fb(x_))))[0].numpy()
    print('  band env kurt',[round(float(kurtosis(e[k])),2) for k in range(5)],'cv',[round(float(e[k].std()/e[k].mean()),2) for k in range(5)])
    # envelope spectrum (plain) bands 0,1 peaks in orders
    for k in (0,1):
        ee=e[k]-e[k].mean(); S=np.abs(np.fft.rfft(ee*np.hanning(len(ee))));f=np.fft.rfftfreq(len(ee),1/1500)
        m=(f>5)&(f<500); S=S[m];f=f[m]
        z=(S-S.mean())/S.std()
        top=np.argsort(-z)[:6]
        print('  b',k,[(round(f[t]/fr,2),round(z[t],1)) for t in top])
