import numpy as np, torch, t2w_base as tb
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
print(y,R)
for i in range(5):
    x=torch.tensor(X[i:i+1,None])
    net=tb.HandNet(R[i])
    yb=torch.relu(net.fb(x)); a=net.absum(yb)  # |band|
    bands=net.fb(x)[:,0::2]
    k=(bands**4).mean(-1)/(bands**2).mean(-1)**2
    print(i,'kurt',np.round(k.numpy()[0],2),'rms',np.round(bands.pow(2).mean(-1).sqrt().numpy()[0],4))
    e=net.pool(a); z=torch.relu(net.fourier(e)); B,K,_=z.shape
    m=torch.nn.functional.max_pool1d(z.view(B*K,1,-1),8,8).view(B,K,net.F); zs=net.norm(m)
    g=net.gather(zs).view(B*K,1,-1); g=net.slotmax(g).view(B,K,net.nh)
    print(' slots z per band (IR4,B3,OR2):'); print(np.round(g.numpy()[0],2))
    top=zs[0].topk(3,dim=-1)
    print(' top bins', [(list(tb.FGRID[top.indices[k].numpy()]),list(np.round(top.values[k].numpy(),1))) for k in range(K)])
