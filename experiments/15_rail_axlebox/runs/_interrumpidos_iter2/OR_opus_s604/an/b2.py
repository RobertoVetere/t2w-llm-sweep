# synthetic OR fault with speed ramp over the window, on healthy background; iter1 at mean rpm
import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp15/OR_opus_s604')
import iter1, t2w_base as tb
d=np.load('/tmp/wsp15/OR_opus_s604/cases.npz'); X=d['X'][:,0].astype(float)
fs=48000; N=192000; o=tb.fault_orders(); rng=np.random.default_rng(1)
def train(order, rpm, ramp, amp_rel=0.5, base=None, slip=0.01, fres=3500):
    fr0=rpm/60; t=np.arange(N)/fs
    fr=fr0*(1+ramp*(t/(N/fs)-0.5))
    ang=np.cumsum(fr)/fs*order   # cycles of fault
    x=np.zeros(N); k=np.floor(ang); idx=np.where(np.diff(k)>0)[0]
    idx=(idx+rng.normal(0,slip*fs/(order*fr0),len(idx))).astype(int); idx=idx[(idx>=0)&(idx<N)]
    x[idx]=1
    h=np.exp(-np.arange(400)/fs*800)*np.sin(2*np.pi*fres*np.arange(400)/fs)
    s=np.convolve(x,h)[:N]; return s/np.std(s)*np.std(base)*amp_rel
for rpm in [200,500,1500]:
    net=iter1.Net(rpm)
    for ramp in [0,0.02,0.05,0.1,0.2]:
        row=[]
        for amp in [0.5,0.25]:
            s=train(o['bpfo'],rpm,ramp,amp,X[1])
            out=net(torch.tensor((X[1]+s)[None,None],dtype=torch.float32))[0].numpy()
            row.append(np.round(out,1))
        print(rpm,ramp,row)
