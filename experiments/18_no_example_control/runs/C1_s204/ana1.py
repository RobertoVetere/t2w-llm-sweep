import numpy as np, torch, sys
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders(); print(o)
for i in range(6):
    x=X[i].astype(float); print(i,y[i],rpm[i],'rms',x.std(),'kurt',((x-x.mean())**4).mean()/x.var()**2)
    fr=rpm[i]/60
    for lo,hi in tb.BANDS[:3]:
        h=tb.bandpass(lo,hi); s=np.convolve(x,h,'valid'); e=np.abs(s); e=e.reshape(-1,32)[: (len(e)//32)].mean(1) if False else np.abs(s)[:len(s)//32*32].reshape(-1,32).mean(1)
        e=e-e.mean(); E=np.abs(np.fft.rfft(e*np.hanning(len(e)),n=len(e)*4)); f=np.fft.rfftfreq(len(e)*4,1/1500)
        m=(f>=5)&(f<=600); z=(E[m]-E[m].mean())/E[m].std(); fm=f[m]
        top=np.argsort(z)[-6:][::-1]
        print('  band',lo,hi,'rmsband',s.std().round(4),'top', [(round(fm[t],1),round(fm[t]/fr,2),round(z[t],1)) for t in top])
