import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,R=d['X'],d['rpm']
o=tb.fault_orders(); b,f=o['bsf'],o['ftf']
cands={'BPFI':o['bpfi'],'3BPFI':3*o['bpfi'],'BPFI-1':o['bpfi']-1,'BPFI+1':o['bpfi']+1,'BPFO':o['bpfo'],'2BPFO':2*o['bpfo'],
 'BSF':b,'2BSF':2*b,'4BSF':4*b,'BSF+F':b+f,'2BSF-F':2*b-f,'2BSF+F':2*b+f,'4BSF-F':4*b-f,'4BSF+F':4*b+f, '3BSF':3*b}
for i in range(5):
    x=torch.tensor(X[i:i+1,None]); net=tb.HandNet(R[i]); fr=R[i]/60
    e=net.pool(net.absum(torch.relu(net.fb(x)))); e=e/e.mean(-1,keepdim=True)
    z=torch.relu(net.fourier(e)); B,K,_=z.shape
    m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,net.F)
    zz=((m-m.mean(-1,keepdim=True))/m.std(-1,unbiased=False,keepdim=True))[0].numpy()
    row=[]
    for n,mu in cands.items():
        f0=mu*fr; idx=np.where(np.abs(tb.FGRID-f0)<=0.01*f0+1)[0]
        row.append(zz[:,idx].max(1))
    row=np.array(row)
    print(i, ' '.join(f'{n}:{v:.1f}' for n,v in zip(cands,row.max(1))))
