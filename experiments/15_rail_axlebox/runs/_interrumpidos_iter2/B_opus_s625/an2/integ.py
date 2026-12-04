import sys, numpy as np, torch
sys.path.insert(0,'/tmp/wsp15/B_opus_s625')
import iter1
d=np.load('/tmp/wsp15/B_opus_s625/cases.npz'); X=torch.tensor(d['X']); rpm=d['rpm']
for i in range(6):
    net=iter1.Net(float(rpm[i])); fr=rpm[i]/60
    x=X[i:i+1]
    y=torch.relu(net.fb(x)); e=net.pool(net.absum(y)); e=e-e.mean(-1,keepdim=True)
    E=torch.fft.rfft(e*net.hann,n=iter1.NFFT).abs(); E[...,0]=0
    med=E[...,net.bg_idx].median(-1,keepdim=True).values; R=(E/med)[0]
    f=np.arange(R.shape[-1])*iter1.DF
    out=[]
    for n in range(1,13):
        idx=np.abs(f-n*fr)<=0.01*n*fr+iter1.DF
        out.append(R[:,idx].max(-1).values.numpy().round(1))
    print(i, np.array(out).T)
