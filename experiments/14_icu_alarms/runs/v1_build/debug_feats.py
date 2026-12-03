import numpy as np, torch, math
from icu_v1 import Net, FS
import synth_test as st
net=Net()
rng=np.random.default_rng(1)
for case in ["vt","vt_holter","vt_noisy","sinus","sinus_tach","bbb_tach"]:
    for N in [1250,4000]:
        X=torch.tensor(np.stack([st.make(case,rng,N) for _ in range(6)]),dtype=torch.float32)
        B=X.shape[0]
        ecg=net._bandpass(X[:,0:2].reshape(B*2,1,N),net.lp_ecg).reshape(B,2,N)
        fw=ecg.flip(-1).unfold(-1,750,125).flip(-1)[:,:,:9]
        r=net._acf(fw); rf,lag=net._peak_max(r,*net.lag_fast)
        e=fw-fw.mean(-1,keepdim=True); d=e[...,1:]-e[...,:-1]
        fm=torch.sqrt((d**2).mean(-1)/(e**2).mean(-1))*FS/(2*math.pi)
        print(case,N,"rfast lead0 w0..",np.round(rf[:,0,:4].numpy(),2).tolist()[:3])
        print("   fm lead0",np.round(fm[:,0,:4].numpy(),1).tolist()[:3], "f0", np.round((FS/lag[:,0,:2]).numpy(),1).tolist()[:3])
