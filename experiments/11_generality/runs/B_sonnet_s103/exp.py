import numpy as np, torch, t2w_base as T
d=np.load('cases.npz');X,y,rpm=d['X'],d['y'],d['rpm']
o=T.fault_orders()
def mk(B):
    def t():
        o=T.fault_orders()
        return {"IR":[(o["bpfi"],1.0),(3*o["bpfi"],1.0),(o["bpfi"]-1,.5),(o["bpfi"]+1,.5)],
                "OR":[(o["bpfo"],1.0),(2*o["bpfo"],1.0)],"B":B(o)}
    return t
for name,B in {'base':lambda o:[(2*o['bsf'],1),(4*o['bsf'],1),(o['bsf'],.5)],
 'ftf':lambda o:[(2*o['bsf'],1),(4*o['bsf'],1),(o['bsf'],.5),(o['ftf'],1)],
 'ftf2':lambda o:[(2*o['bsf'],1),(o['bsf'],.5),(o['ftf'],1)],
 'nofour':lambda o:[(2*o['bsf'],1),(o['bsf'],1),(o['ftf'],1)]}.items():
    T.templates=mk(B)
    print(name)
    for i in range(6):
        n=T.HandNet(float(rpm[i]))
        with torch.no_grad(): out,sc=n(torch.tensor(X[i:i+1,None]),True)
        print(' ',y[i],sc.numpy().round(2))
