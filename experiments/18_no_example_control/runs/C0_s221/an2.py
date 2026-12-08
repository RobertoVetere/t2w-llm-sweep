import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,R=d['X'],d['rpm']
for i in range(5):
    x=torch.tensor(X[i:i+1,None]); net=tb.HandNet(R[i])
    e=net.pool(net.absum(torch.relu(net.fb(x))))
    z=torch.relu(net.fourier(e)); B,K,_=z.shape
    m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,net.F)
    print(i,'env mean',np.round(e.mean(-1).numpy()[0],4),'spec var',m.var(-1).numpy()[0])
    mn=m/e.mean(-1,keepdim=True)
    zz=(mn-mn.mean(-1,keepdim=True))/mn.std(-1,keepdim=True)
    t=zz[0].topk(2,dim=-1)
    print('  true z top', [(list(tb.FGRID[t.indices[k].numpy()]),list(np.round(t.values[k].numpy(),1))) for k in range(K)])
