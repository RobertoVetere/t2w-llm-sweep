import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s623')
import numpy as np, torch, iter1, t2w_base as tb
rng=np.random.default_rng(2)
for rpm in [300,500,1000,1800]:
    net=iter1.Net(rpm)
    try: v1=tb.Net(rpm)
    except Exception: v1=None
    fa=0; fav=0; n=0
    for b in range(4):
        x=torch.tensor(rng.normal(0,1,(16,1,192000)),dtype=torch.float32)
        fa+=(net(x).argmax(1)!=0).sum().item(); n+=16
        if v1 is not None: fav+=(v1(x).argmax(1)!=0).sum().item()
    print(rpm,'iter1 FA',fa,'/',n,' v1 FA',fav if v1 else 'n/a')
