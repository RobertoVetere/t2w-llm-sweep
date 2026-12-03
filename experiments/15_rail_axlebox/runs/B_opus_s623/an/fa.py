import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s623')
import numpy as np, torch, iter1, t2w_base as tb
rng=np.random.default_rng(1)
for geom in [None,(9,0.3126,1.537,0.0)]:
    if geom: tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geom
    for rpm in [200,500,1000,2000]:
        net=iter1.Net(rpm)
        x=torch.tensor(rng.normal(0,1,(16,1,192000)),dtype=torch.float32)
        sc=net(x)[:,1:]
        print(geom is not None, rpm, 'nslip',len(net.slips),'max scores IR,B,OR', sc.max(0).values.numpy().round(2), 'FA',(sc.max(1).values>3).sum().item(),'/16')
