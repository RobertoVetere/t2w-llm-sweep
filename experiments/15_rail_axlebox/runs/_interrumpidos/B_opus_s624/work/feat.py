import numpy as np, sys, math, torch
sys.path.insert(0,'/tmp/wsp15/B_opus_s624')
import t2w_base as b
d=np.load('/tmp/wsp15/B_opus_s624/cases.npz'); X=torch.tensor(d['X'])
FS=48000; POOL=16; FE=FS/POOL
K=len(b.BANDS); w=np.zeros((2*K,1,b.TAPS))
for k,(lo,hi) in enumerate(b.BANDS):
    h=b.bandpass(lo,hi)[::-1]; w[2*k,0]=h; w[2*k+1,0]=-h
fb=torch.tensor(w,dtype=torch.float32)
y=torch.relu(torch.nn.functional.conv1d(X,fb)); y=y[:,0::2]+y[:,1::2]
e=torch.nn.functional.avg_pool1d(y,POOL,POOL); L=e.shape[-1]
e=e-e.mean(-1,keepdim=True); hw=torch.hann_window(L,periodic=False)
A=torch.fft.rfft(e*hw).abs(); f=np.fft.rfftfreq(L,1/FE); df=f[1]
fr=500/60; Wb=int(round(1.0*fr/df))
Ap=torch.nn.functional.pad(A,(Wb,Wb),mode='replicate')
fl=Ap.unfold(-1,2*Wb+1,1).median(-1).values
R=A/fl
o=b.fault_orders()
def line(mult,rel):
    f0=mult*fr; tol=rel*f0+df
    idx=np.where(np.abs(f-f0)<=tol)[0]
    return R[:,:,idx].max(-1).values
names={'ftf':(o['ftf'],.02),'2ftf':(2*o['ftf'],.02),'bsf':(o['bsf'],.02),'2bsf':(2*o['bsf'],.02),'2bsf-f':(2*o['bsf']-o['ftf'],.02),'2bsf+f':(2*o['bsf']+o['ftf'],.02),'4bsf':(4*o['bsf'],.02),
'bpfo':(o['bpfo'],.01),'2bpfo':(2*o['bpfo'],.01),'bpfi':(o['bpfi'],.01),'3bpfi':(3*o['bpfi'],.01),'bpfi-1':(o['bpfi']-1,.01),'bpfi+1':(o['bpfi']+1,.01),'1x':(1,.01)}
V={k:line(*v) for k,v in names.items()}
for k in range(K):
    print('band',b.BANDS[k])
    for i in range(6):
        print(i,' '.join(f'{n}:{V[n][i,k]:.1f}' for n in names))
