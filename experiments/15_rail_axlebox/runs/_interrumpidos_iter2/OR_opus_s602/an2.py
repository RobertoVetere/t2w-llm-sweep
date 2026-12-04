import numpy as np, torch, iter1, t2w_base as tb
d=np.load('cases.npz'); X=torch.tensor(d['X']); print(d['rpm'], d['y'])
net=iter1.Net(500)
# per-line z per band
x=X[:, :, :iter1.WIN]
y=torch.relu(net.fb(x)); e=net.pool(net.absum(y))[:,:,:net.L]; e=e-e.mean(-1,keepdim=True)
spec=torch.fft.rfft(e*net.hann,dim=-1).abs()
peak=torch.matmul(spec,net.G.t()).view(6,net.K,net.nh,net.S).amax(-1)
bgv=spec[:,:,net.BI]; bgv=torch.where(net.BM,bgv,torch.full_like(bgv,float('nan'))); med=torch.nanmedian(bgv,-1).values
z=(peak/med)**2-net.log2n
np.set_printoptions(precision=1,suppress=True,linewidth=200)
for i in range(6): print(i, z[i].numpy())
# integer shaft harmonics ratio
df=net.hann.shape[0]; fb=np.arange(spec.shape[-1])*3000/net.L
S=spec.numpy()
for i in range(6):
    row=[]
    for k in range(1,13):
        f0=k*500/60; m=np.abs(fb-f0)<=0.3; bg=(np.abs(fb-f0)<12)
        row.append(S[i,:,m].max(-1)/np.median(S[i,:,bg],-1) if False else (S[i][:,m].max(-1)/np.median(S[i][:,bg],-1)).max())
    print(i,'shaft k=1..12',np.round(row,1))
