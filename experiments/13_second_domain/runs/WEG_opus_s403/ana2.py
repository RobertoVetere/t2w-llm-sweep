import numpy as np, torch, math, importlib
m=importlib.import_module('iter1')
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=m.Net({'P':1,'rated_slip':0.042}); F=net.features(X)
bh=F['bin_hz']
for i in range(6):
    r=F['rel_db'][i].numpy(); k0=int(F['k0'][i]); f=float(F['f0'][i])
    fl=float(net.floor_db(F,i))
    # low-freq slip line 1.5-6 Hz
    ks=np.arange(int(1.5/bh),int(6/bh)); j=ks[r[ks].argmax()]; sf=j*bh
    # BRB band
    offs=np.arange(int(round(m.RES_BINS/1/bh)),int(9.1/bh))
    L=r[k0-offs]; U=r[k0+offs]; jl=offs[L.argmax()]
    print(i,d['y'][i],d['load'][i],'floor %.1f'%fl,'sf %.2f Hz %.1f dB'%(sf,r[j]),
      'Lmax at 2sf=%.2f %.1f dB, U there %.1f'%(jl*bh,L.max(),r[k0+jl]),
      'pred 2sf from sf: %.2f; L there %.1f U %.1f'%(2*sf,r[k0-int(round(2*sf/bh))-2:k0-int(round(2*sf/bh))+3].max(),r[k0+int(round(2*sf/bh))-2:k0+int(round(2*sf/bh))+3].max()))
