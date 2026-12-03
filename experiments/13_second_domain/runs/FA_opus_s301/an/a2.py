import numpy as np, torch, sys, math
sys.path.insert(0,'/tmp/wsp13/FA_opus_s301')
import t2w_base as tb
d=np.load('cases.npz'); X=torch.tensor(d['X'])
net=tb.Net({'P':1,'rated_slip':0.04})
for C in (3,1):
  x=X[:,:C]; f=net.features(x); T,bh=f['T'],f['bin_hz']; res=tb.RES_BINS/T
  for i in range(6):
    fr=float(f['f0'][i]); smax=net.slip_max(fr)
    o_lo=max(int(math.floor(fr*(1-smax)/bh)),int(math.ceil(res/bh))); o_hi=int(math.ceil(fr/bh))
    off=torch.arange(o_lo,o_hi+1); L,U=net.pair_db(f,i,off)
    low_ok=(fr-off.double()*bh)>=res
    sc=torch.where(low_ok,0.5*(L+U),U); j=int(sc.argmax())
    print(C,i,'fr=%.3f upper=%.3f L=%.1f U=%.1f lowok=%s score=%.1f floor=%.1f'%(off[j]*bh,fr+off[j]*bh,L[j],U[j],bool(low_ok[j]),sc[j],net.floor_db(f,i)))
