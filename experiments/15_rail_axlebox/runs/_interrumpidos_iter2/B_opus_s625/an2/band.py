import sys, numpy as np, torch
sys.path.insert(0,'/tmp/wsp15/B_opus_s625')
import iter1
d=np.load('/tmp/wsp15/B_opus_s625/cases.npz'); X=torch.tensor(d['X']); rpm=d['rpm']
for i in range(6):
    net=iter1.Net(float(rpm[i]))
    x=X[i:i+1]
    y=torch.relu(net.fb(x)); e=net.pool(net.absum(y)); e=e-e.mean(-1,keepdim=True)
    E=torch.fft.rfft(e*net.hann,n=iter1.NFFT).abs(); E[...,0]=0
    med=E[...,net.bg_idx].median(-1,keepdim=True).values; R=E/med
    lines=R[...,net.line_idx].max(-1).values[0]
    print('case',i, 'kurt', [round(float(((ee-ee.mean())**4).mean()/((ee-ee.mean())**2).mean()**2),1) for ee in y[0,::2]])
    for k in range(5):
        print('  band',iter1.BANDS[k],'IR',lines[k,0:4].numpy().round(1),'B',lines[k,4:8].numpy().round(1),'OR',lines[k,8:11].numpy().round(1),'FTF',lines[k,11].numpy().round(1), 'rms',float(e[0,k].std()))
