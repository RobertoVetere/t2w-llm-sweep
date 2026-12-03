import numpy as np, torch, math, importlib, sys
sys.argv=['x']
import t2w_base as tb
from sim import sim
def run(geom, scale):
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=geom
    rng=np.random.default_rng(1)
    for rpm in [200,500,1000]:
        net=tb.Net(rpm); res=[]
        for kind in ['N','IR','B','OR']:
            for amp in ((0.5,1,2,4) if kind!='N' else [0]*3):
                x=torch.tensor(sim(kind,rpm,amp,rng)*scale,dtype=torch.float32)[None,None]
                with torch.no_grad(): p=net(x).argmax(1).item()
                res.append(f"{kind}{amp}:{'NIBO'[p]}")
        print(rpm,' '.join(res))
for sc in [1.0]:
    print('v1 FAG scale',sc); run((15,0.17944,1.0,math.radians(12.3)),sc)
print('v1 6205 scale 1'); run((9,0.3126,1.537,0.),1.0)
