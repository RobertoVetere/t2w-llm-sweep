import numpy as np, torch, sys, math
sys.path.insert(0,'.'); sys.path.insert(0,'an')
import t2w_base as tb, iter1
exec(open('an/synth.py').read().split("geoms=")[0])
geoms={'22205':(15,0.17944,1.0,math.radians(12.3)),'6205':(9,0.3126,1.537,0.0),'NU_cyl':(14,0.15,1.0,0.0)}
only=sys.argv[1:] 
tot={'new':0,'v1':0}; n=0
for gname,g in geoms.items():
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=g
    for rpm in (200,500,1000,2000):
        net=iter1.Net(rpm); v1=tb.Net(rpm) if rpm<2000 else None
        for cls in ('N','IR','B','OR'):
            for amp in ((0.01,) if cls=='N' else (0.01,0.03)):
                pn=pv='';zs=[]
                for k in range(3):
                    x=background(rpm,k)
                    if cls!='N': x=x+fault(cls,rpm,rng.choice([3000,7000]),amp)
                    xt=torch.tensor(x[None,None],dtype=torch.float32)
                    with torch.no_grad(): o=net(xt); ov=v1(xt) if v1 else torch.zeros(1,4); z=net.scores(xt).max(1).values[0]
                    pn+=iter1.CLASSES[int(o.argmax())][0]; pv+=iter1.CLASSES[int(ov.argmax())][0]
                    zs.append(z.numpy().round(0).astype(int).tolist())
                c=cls[0]; tot['new']+=pn.count(c); tot['v1']+=pv.count(c); n+=3
                print(gname,rpm,cls,amp,'new',pn,'v1',pv,zs,flush=True)
print(tot,n)
