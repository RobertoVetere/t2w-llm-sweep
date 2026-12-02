import numpy as np, torch
from analysis_tools import synth, rng
from t2w_base import HandNet, WIN
from iter1 import Net
for rpm in [1730,1797]:
    v1=HandNet(rpm); n1=Net(rpm)
    Xn=rng.standard_normal((200,WIN)).astype(np.float32); t=torch.tensor(Xn[:,None])
    print(rpm,'white noise v1',np.bincount(v1(t).argmax(1).numpy(),minlength=4),'iter1',np.bincount(n1(t).argmax(1).numpy(),minlength=4))
    for kind in ['OR','IR']:
        for snr in [0.1,0.3,1,3,6]:
            for jit in [0.01,0.02,0.03]:
                X=torch.tensor(synth(kind,rpm,30,snr=snr,jit=jit)[:,None])
                a=v1(X).argmax(1).numpy(); b=n1(X).argmax(1).numpy()
                if (a!=b).any(): print(rpm,kind,snr,jit,'v1',np.bincount(a,minlength=4),'iter1',np.bincount(b,minlength=4))
print('done')
