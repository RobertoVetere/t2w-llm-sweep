import numpy as np, sys, os
exec(open('_analysis/proto.py').read().split('C=np.zeros')[0].replace("SLIP=float(sys.argv[1]) if len(sys.argv)>1 else 0.05","SLIP=0.05").replace("EXPL=int(sys.argv[2]) if len(sys.argv)>2 else 1","EXPL=0"))
SC=float(sys.argv[1]); SB=float(sys.argv[2]); SBW=float(sys.argv[3]); EXP=int(sys.argv[4]); Z0=float(sys.argv[5])
bpfi,bpfo,bsf,ftf=o['bpfi'],o['bpfo'],o['bsf'],o['ftf']
def lines(a,sc,sb):
    BI=bpfi+nb*ftf*sc; BO=bpfo*(1-sc); F=ftf*(1-sc); BS=bsf*(1-sb)
    return {'IR':[(BI,1),(BI-1,.5),(BI+1,.5)],
            'B':[(2*BS,1),(BS,.5),(F,1)]+([(2*BS-F,SBW),(2*BS+F,SBW)] if SBW>0 else []),
            'OR':[(BO,1),(2*BO,1)]}
C=np.zeros((4,4),int)
for i in range(20):
    zs,oc=zspec(i); fr=rpm[i]/60
    best={}
    zbpfi_max=max(zat(zs,(bpfi+nb*ftf*sc)*fr*(1+a)).max() for a in (-.01,0,.01) for sc in np.linspace(0,SC,5))
    for a in (-.01,-.005,0,.005,.01):
        for sc in np.linspace(0,SC,5):
            for sb in np.arange(0,SB+1e-9,0.005):
                L=lines(a,sc,sb); zcar=zat(zs,(bpfi+nb*ftf*sc)*fr*(1+a))
                for c,ls in L.items():
                    v=0; W=0
                    for m,w in ls:
                        zz=np.maximum(zat(zs,m*fr*(1+a))-Z0,0)
                        if EXP and c=='B':
                            # explained-away if within resolution of BPFI-k sidebands
                            for k in (1,2,3):
                                for scc in np.linspace(0,SC,5):
                                    if abs(m-(bpfi+nb*ftf*scc-k))*fr<=2.0: zz=np.maximum(zz-zbpfi_max,0)
                        v=v+w*zz; W+=w
                    v=(v/W).max()
                    if v>best.get(c,-9): best[c]=v
    out=np.array([3-3*oc,best['IR'],best['B'],best['OR']]); p=out.argmax(); C[y[i],p]+=1
    print(i,y[i],p,' '.join(f'{v:6.2f}' for v in out), '' if p==y[i] else '<--')
print(C, np.mean(np.diag(C)/C.sum(1)))
