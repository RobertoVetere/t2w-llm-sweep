import numpy as np,torch,sys,math
sys.path.insert(0,'.')
import t2w_base as tb
d=np.load('cases.npz'); X=torch.tensor(d['X']);y=d['y']
n=tb.Net({'P':1,'rated_slip':0.042})
F=n.features(X)
bh=F['bin_hz']
for i in range(6):
    r=F['rel_db'][i].numpy(); p=F['pooled_db'][i].numpy(); k0=int(F['k0'][i])
    f=float(F['f0'][i])
    fl=float(n.floor_db(F,i))
    # SE argmax
    print('case',i,'y',y[i],'f0 %.3f'%f,'floor %.1f'%fl)
    # spectrum near f: offsets 0..10 Hz both sides, every 0.25 Hz
    offs=np.arange(0,10.01,0.5)
    print(' lower', ' '.join('%5.1f'%r[k0-int(round(o/bh))] for o in offs))
    print(' upper', ' '.join('%5.1f'%r[k0+int(round(o/bh))] for o in offs))
    print(' 2f region 115..121:', ' '.join('%5.1f'%r[int(round(fq/bh))] for fq in np.arange(115,121.01,0.5)))
