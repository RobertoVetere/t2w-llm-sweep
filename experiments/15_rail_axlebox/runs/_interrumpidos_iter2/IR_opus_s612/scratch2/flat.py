import sys; sys.path.insert(0,'/tmp/wsp15/IR_opus_s612')
import importlib, numpy as np, torch, t2w_base as t
mod=importlib.import_module(sys.argv[1])
d=np.load('/tmp/wsp15/IR_opus_s612/cases.npz'); X=d['X']
fs=48000; N=192000; rng=np.random.default_rng(1)
def train(rate, amp, fres=5000, jit=0.002):
    sig=np.zeros(N); tk=rng.uniform(0,1/rate)
    while tk<N/fs:
        sig[int(tk*fs)]+=amp*(1+0.2*rng.standard_normal()); tk+=1/rate*(1+jit*rng.standard_normal())
    n=np.arange(600)/fs; h=np.exp(-n*600)*np.sin(2*np.pi*fres*n)
    return np.convolve(sig,h)[:N]
for rpm in [float(a) for a in sys.argv[2:]] or [200,350,500,800,1200,2000]:
    fr=rpm/60; net=mod.Net(rpm)
    for amp in (0.01,0.03,0.1,0.3):
        res=[]
        for i in range(1,6):
            x=X[i,0]+train(fr,amp)
            out=net(torch.tensor(x,dtype=torch.float32).view(1,1,-1))[0].numpy()
            res.append('NIBO'[int(out.argmax())]+'%.0f'%out[1:].max())
        print(rpm,amp,res)
