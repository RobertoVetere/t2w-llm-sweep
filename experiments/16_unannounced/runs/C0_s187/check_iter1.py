import numpy as np, torch, t2w_base as tb, iter1
d=np.load('cases.npz'); X,y,rpm=d['X'],d['y'],d['rpm']
fr=29.0
for i in range(5):
    x=torch.tensor(X[i:i+1,None])
    with torch.no_grad():
        a=tb.HandNet(float(rpm[i]))(x); b=iter1.Net(float(rpm[i]))(x)
    print(i,a.numpy().round(2),b.numpy().round(2),int(b.argmax()))
# synthetic IR sanity: impulses at BPFI, modulated at 1x, ringing at 4 kHz, plus healthy case
t=np.arange(24000)/48000; r=1730/60; fi=tb.fault_orders()['bpfi']*r
sig=np.zeros(24000)
for k in range(int(0.5*fi)):
    t0=k/fi; n=int(t0*48000); amp=1+0.5*np.cos(2*np.pi*r*t0)
    L=min(400,24000-n); tt=np.arange(L)/48000
    sig[n:n+L]+=amp*np.exp(-tt*1500)*np.sin(2*np.pi*4000*tt)
for A in [0.02,0.05,0.1]:
    xs=torch.tensor((X[0]+A*sig)[None,None],dtype=torch.float32)
    with torch.no_grad(): print('synthIR',A,tb.HandNet(1730.)(xs).numpy().round(2),iter1.Net(1730.)(xs).numpy().round(2))
net=iter1.Net(1730.)
for A in [0.2,0.5,1.0]:
    xs=torch.tensor((X[0]+A*sig)[None,None],dtype=torch.float32)
    with torch.no_grad():
        yb=torch.relu(net.fb(xs)); e=net.pool(net.absum(yb)); z=torch.relu(net.fourier(e))
        m=torch.nn.functional.max_pool1d(z.view(5,1,-1),8,8).view(1,5,-1); zs=net.norm(m)
        g=net.slotmax(net.gather(zs).view(5,1,-1)).view(1,5,net.nh)
    print(A, net(xs).numpy().round(2)); print(g[0].numpy().round(1))
