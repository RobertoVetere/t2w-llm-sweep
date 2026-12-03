import numpy as np, torch
import t2w_base as t
d=np.load('cases.npz'); X=d['X']; rpm=500
net=t.HandNet(rpm); fr=rpm/60; ftf=t.fault_orders()['ftf']*fr
for i in range(6):
    x=torch.tensor(X[i:i+1]); x=x/x.std()
    with torch.no_grad(): e=net.pool(net.absum(torch.relu(net.fb(x))))[0].numpy()
    out=[]
    for k in range(5):
        s=e[k]-e[k].mean(); n=len(s); S=np.abs(np.fft.rfft(s*np.hanning(n))); f=np.fft.rfftfreq(n,1/1500)
        for mult in (1,2):
            f0=mult*ftf
            line=S[abs(f-f0)<=0.5].max()
            fl=S[(abs(f-f0)>1.0)&(abs(f-f0)<3.0)&(f>0.5)]
            out.append(line/fl.mean())
    print(i,np.array(out).reshape(5,2).round(1).tolist())
