# Synthetic sanity check only (not used to set any weight): impacts at a fault
# frequency ringing a 4 kHz resonance, plus the healthy recording as background.
import numpy as np, torch, t2w_base as tb, iter1
d=np.load('cases.npz'); fs=48000; t=np.arange(24000)/fs
def sig(fd, fr, mod, amp, base):
    x=np.zeros(24000); ring=np.exp(-800*t[:200])*np.sin(2*np.pi*4000*t[:200])
    for ti in np.arange(0,0.5,1/fd):
        i=int(ti*fs); a=amp*(1+0.8*np.cos(2*np.pi*fr*ti) if mod else amp)
        seg=ring[:24000-i]; x[i:i+len(seg)]+=a*seg
    return (base+x).astype(np.float32)
o=tb.fault_orders()
for amp in (0.02,0.05,0.1,0.3):
  for name,k,mod in [('IR','bpfi',1),('OR','bpfo',0),('B','bsf',0)]:
    r=int(d['rpm'][0]); fr=r/60; f=o[k]*fr*(2 if name=='B' else 1)
    x=torch.tensor(sig(f,fr,mod,amp,d['X'][0])).view(1,1,-1)
    print(amp,name,iter1.Net(r)(x).numpy().round(1), 'v1',tb.HandNet(r)(x).numpy().round(1))
print('rms healthy',d['X'][0].std())
