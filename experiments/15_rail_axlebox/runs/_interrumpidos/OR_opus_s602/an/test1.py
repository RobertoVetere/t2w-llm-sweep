import numpy as np, torch, time, iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=iter1.Net(500)
print('taps',iter1.TAPS,'mh',net.mh,'nbins',[len(s) for s in net.slots], net.corr.numpy().round(2))
t=time.time(); out,sc=net(X,return_scores=True); print('time',time.time()-t)
print(np.round(out.numpy(),2)); print(np.round(sc.numpy(),2)); print(out.argmax(1).numpy(), d['y'])
bits=net.spectrum_bits(X)
g=net.gather(bits).view(6,8,net.nh,net.S).max(-1).values-net.corr
torch.set_printoptions(precision=1,linewidth=200,sci_mode=False)
for i in range(6): print(i, g[i].relu())
print(np.round(net(X*1e4).numpy(),2)[:,])
