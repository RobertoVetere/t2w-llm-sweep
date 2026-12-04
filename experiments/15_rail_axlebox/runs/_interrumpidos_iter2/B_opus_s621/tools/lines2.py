import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s621')
import numpy as np, torch, iter1
d=np.load('/tmp/wsp15/B_opus_s621/cases.npz')
names=[(c,m) for c in ["IR","B","OR","CAGE"] for m,w in iter1.lines()[c]]
for i in range(6):
    net=iter1.Net(float(d['rpm'][i])); x=torch.tensor(d['X'][i:i+1])
    Sp=net.envelope_spectrum(x); B,K,_=Sp.shape
    peak=Sp.index_select(-1,net.gidx).view(B,K,net.nl,net.S).max(-1).values
    r=Sp.index_select(-1,net.ridx).view(B,K,net.nl,net.R); r=torch.where(net.rvalid,r,torch.full_like(r,float('nan')))
    a=(peak/torch.nanmedian(r,-1).values)[0].numpy()
    print('case',i,d['y'][i])
    print('      '+' '.join('%s%.2f'%(c[0],m) for c,m in names))
    for k in range(K): print('  b%d '%k+' '.join('%6.1f'%v for v in a[k]))
