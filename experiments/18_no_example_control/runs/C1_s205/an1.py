import numpy as np, torch, sys
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
o=tb.fault_orders(); print(o)
from scipy.signal import butter,sosfiltfilt,hilbert
for i in range(6):
    x=X[i].astype(float); fr=rpm[i]/60
    print('win',i,y[i],rpm[i],'rms',x.std(),'kurt',((x-x.mean())**4).mean()/x.var()**2)
    for lo,hi in [(500,1500),(1000,3000),(2000,4000),(3000,6000),(4000,8000),(6000,10000)]:
        sos=butter(4,[lo,hi],'bandpass',fs=48000,output='sos')
        e=np.abs(hilbert(sosfiltfilt(sos,x))); e-=e.mean()
        S=np.abs(np.fft.rfft(e*np.hanning(len(e)),n=48000*4)); f=np.fft.rfftfreq(48000*4,1/48000)
        m=(f>5)&(f<600); Sm=S[m]; fm=f[m]; z=(Sm-Sm.mean())/Sm.std()
        top=np.argsort(z)[::-1][:6]
        print(f'  {lo}-{hi} kurt band', end=' ')
        out=[]
        for k in ['ftf','bsf']:
            for h in [1,2,3,4]:
                f0=h*o[k]*fr; sel=np.abs(fm-f0)<=0.01*f0+1; out.append(f'{h}{k}:{z[sel].max():.1f}')
        print(' '.join(out),' top:',[(round(fm[t]/fr,2),round(z[t],1)) for t in top])
