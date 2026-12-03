import numpy as np,torch,sys,math
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
n=iter1.Net({'P':1,'rated_slip':0.042}); F=n.features(X)
for i in range(6):
    ms=n.modulation_spectrum(X,F,i); a=ms['amp']; bh=ms['bin_hz']; nf=ms['nfft']
    offs=np.arange(0,16.01,0.5)
    L=[20*np.log10(float(a[int(round(-o/bh))%nf])) for o in offs]
    U=[20*np.log10(float(a[int(round(o/bh))%nf])) for o in offs]
    print('case',i,d['y'][i],d['load'][i])
    print(' off',' '.join('%5.1f'%o for o in offs))
    print(' L  ',' '.join('%5.1f'%v for v in L))
    print(' U  ',' '.join('%5.1f'%v for v in U))
