import numpy as np, sys, math
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float)
N=192000; fs=48000; fx=np.fft.rfftfreq(N,1/fs); df=fs/N
bands=[(1000,2000),(1500,3000),(2000,4000),(3000,6000),(4000,8000),(6000,10000),(8000,12000),(10000,16000),(16000,22000)]
def am_stats(x,rpm,center,halfw,ftf):
    Xf=np.fft.rfft(x); out=[]
    for lo,hi in bands:
        H=((fx>=lo)&(fx<=hi)); a=np.fft.ifft(np.concatenate([2*Xf*H,np.zeros(N-len(Xf))])); e=np.abs(a); e-=e.mean()
        Ef=np.fft.fft(e)
        m=np.zeros(N,bool); fF=np.fft.fftfreq(N,1/fs); m[(fF>=center-halfw)&(fF<=center+halfw)]=True
        nb=np.fft.ifft(Ef*m)  # analytic narrowband
        am=np.abs(nb); am-=am.mean()
        A=np.abs(np.fft.rfft(am*np.hanning(N)))**2
        ref=(fx>0.3*ftf)&(fx<halfw)  # AM can only contain up to halfw*2
        k=np.abs(fx-ftf)<=0.03*ftf+2*df
        out.append(A[k].max()/np.median(A[ref]))
    return np.round(out,1)
o=tb.fault_orders(); fr=500/60
c=2*o['bsf']*fr; ftf=o['ftf']*fr
for i in range(6):
    print(i,'B-band AM@FTF',am_stats(X[i],500,c,ftf*2.5,ftf))
    print(' ','ref band 7.5x',am_stats(X[i],500,7.5*fr,ftf*2.5,ftf))
