import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s623')
import numpy as np, torch, iter1
rng=np.random.default_rng(5)
for rpm in [500,1800]:
    net=iter1.Net(rpm); allsc=[]
    for b in range(8):
        x=torch.tensor(rng.normal(0,1,(16,1,192000)),dtype=torch.float32)
        out,sc=net(x,return_scores=True); allsc.append(sc/torch.tensor(net.thr))
    sc=torch.cat(allsc); print(rpm,'exceed per class (IR,B,OR)',(sc>1).sum(0).tolist(),'of',len(sc),' 99th pct',np.percentile(sc.numpy(),99,axis=0).round(2))
    r=net.envelope_spectrum(x)[0,0]; f=np.fft.rfftfreq(net.Lseg,1/iter1.FENV); 
    for a,b in [(0.2,2),(2,10),(10,20),(20,30)]:
        m=(f>=a*rpm/60)&(f<b*rpm/60); print('   median ratio orders',a,b, r[torch.tensor(m)].median().item())
