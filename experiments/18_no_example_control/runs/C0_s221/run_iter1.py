import numpy as np, torch, iter1, t2w_base as tb
d=np.load('cases.npz'); X,y,R=d['X'],d['y'],d['rpm']
print('TAU',iter1.TAU)
for i in range(5):
    net=iter1.Net(R[i]); out,sc=net(torch.tensor(X[i:i+1,None]),return_scores=True)
    print(i,y[i],out.argmax(1).item(),np.round(out.numpy()[0],2))
# sanity: synthetic ball fault, impacts at 2xBSF exciting 4 kHz resonance, weak, in noise
rng=np.random.default_rng(0); fs=48000; t=np.arange(24000)/fs
for rpm,tag,mult in [(1750,'B',2*tb.fault_orders()['bsf']),(1750,'IR',tb.fault_orders()['bpfi']),(1750,'OR',tb.fault_orders()['bpfo'])]:
    sig=np.zeros(24000); per=fs/(mult*rpm/60)
    for k in np.arange(0,24000,per):
        n=int(k); L=min(400,24000-n); sig[n:n+L]+=np.exp(-np.arange(L)/60)*np.sin(2*np.pi*4000*np.arange(L)/fs)
    x=X[0]+0.15*sig
    out=iter1.Net(rpm)(torch.tensor(x[None,None],dtype=torch.float32)); o2=tb.HandNet(rpm)(torch.tensor(x[None,None],dtype=torch.float32))
    print('synthetic',tag,'iter1',np.round(out.numpy()[0],2),'v1',np.round(o2.numpy()[0],2))
