import sys, math, numpy as np, torch
sys.path.insert(0,'/tmp/wsp15/B_opus_s625')
import t2w_base as b, importlib
mod = importlib.import_module(sys.argv[1])
d=np.load('/tmp/wsp15/B_opus_s625/cases.npz'); X=torch.tensor(d['X']); y=d['y']; rpm=d['rpm']
rng=np.random.default_rng(1)
geos=[(15,0.17944,1.0,math.radians(12.3)),(9,0.3126,1.537,0.0)]
for _ in range(40):
    nb=int(rng.integers(8,25)); r=rng.uniform(0.12,0.3); ang=math.radians(rng.choice([0,0,10,12,15]))
    geos.append((nb,r,1.0,ang))
fa=0; tot=0; rows=[]
for g in geos:
    b.NB,b.DBALL,b.DPITCH,b.ANG=g
    o=b.fault_orders()
    net=mod.Net(500)
    with torch.no_grad(): L=net(X[1:]).numpy()
    p=L.argmax(1); tot+=5; fa+=(p!=0).sum()
    if (p!=0).any(): rows.append((g[0],round(g[1],3),round(math.degrees(g[3])),{k:round(v,3) for k,v in o.items()},p.tolist(),L.max(1).round(2).tolist()))
print('false alarms',fa,'/',tot)
for r in rows: print(r)
