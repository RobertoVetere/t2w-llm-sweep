import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp15/IR_opus_s615'); sys.path.insert(0,'/tmp/wsp15/IR_opus_s615/tools')
import t2w_base as tb, iter1, synth, math
geoms={'FAG22205':(15,0.17944,1.0,math.radians(12.3)),'SKF6205':(9,0.3126,1.537,0.0),'cyl':(14,0.2,1.2,0.0)}
for gname,g in geoms.items():
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=g
    for rpm in [200,500,1000,2000]:
        net=iter1.Net(rpm); v1=tb.Net(rpm)
        res=[];res1=[]
        for kind in ['N','IR','B','OR']:
            for amp in [0.5,1.0]:
                for fres in [3000,9000]:
                    x=torch.tensor(synth.sim(kind,rpm,amp,fres=fres))[None,None]
                    res.append((kind,amp,fres,iter1.Net.forward(net,x).argmax(1).item()))
                    res1.append(v1(x*100).argmax(1).item())
        cls=['N','IR','B','OR']
        acc=np.mean([cls[r[3]]==r[0] for r in res]); acc1=np.mean([cls[p]==r[0] for p,r in zip(res1,res)])
        wrong=[(r[0],r[1],r[2],cls[r[3]]) for r in res if cls[r[3]]!=r[0]]
        print(gname,rpm,'lines',net.nl,'acc iter1',acc,'v1(x100)',acc1, wrong)
