import numpy as np, t2w_base as T
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz');X=d['X'];y=d['y'];rpm=d['rpm']
o=T.fault_orders();print(o,y,rpm)
for i in range(6):
    fr=rpm[i]/60;x=X[i]
    print(i,'rms',x.std(),'kurt',((x-x.mean())**4).mean()/x.var()**2)
    for lo,hi in T.BANDS[:3]:
        sos=butter(4,[lo,hi],btype='band',fs=48000,output='sos')
        e=np.abs(hilbert(sosfiltfilt(sos,x)));e-=e.mean()
        S=np.abs(np.fft.rfft(e*np.hanning(len(e))));f=np.fft.rfftfreq(len(e),1/48000)
        m=(f>5)&(f<600);mu,sd=S[m].mean(),S[m].std()
        out=[]
        for n,k in [('bpfo',o['bpfo']),('bpfi',o['bpfi']),('bsf',o['bsf']),('2bsf',2*o['bsf']),('3bsf',3*o['bsf']),('4bsf',4*o['bsf']),('1x',1),('2x',2)]:
            ff=k*fr;j=(abs(f-ff)<2)&m;out.append('%s:%.1f'%(n,(S[j].max()-mu)/sd))
        print(' ',lo,hi,' '.join(out))
