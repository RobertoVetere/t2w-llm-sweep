import numpy as np, torch, math, importlib
m=importlib.import_module('iter1')
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=m.Net({'P':1,'rated_slip':0.042}); F=net.features(X); bh=F['bin_hz']
for i in range(6):
    k0=int(F['k0'][i]); p=F['pooled_db'][i].numpy(); r=F['rel_db'][i].numpy()
    offs=np.arange(int(math.ceil(m.RES_BINS/bh)),int(math.floor(2*1.8*.042*60/bh))+1)
    L=p[k0-offs];U=p[k0+offs]; sc=np.minimum(L,U+12); j=sc.argmax()
    print(i,d['y'][i],'band %.2f-%.2f'%(offs[0]*bh,offs[-1]*bh),'best off %.2f L %.1f U %.1f score %.1f floor %.1f'%(offs[j]*bh,L[j],U[j],sc[j],net.floor_db(F,i)))
    # print L,U profile at 0.25 Hz steps
    print('   ', ' '.join('%.1f:%.0f/%.0f'%(o*bh,p[k0-o],p[k0+o]) for o in offs[::4]))
