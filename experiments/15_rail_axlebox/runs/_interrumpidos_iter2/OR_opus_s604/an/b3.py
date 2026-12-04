import numpy as np
def orders(NB,r):
    return dict(bpfo=NB/2*(1-r),bpfi=NB/2*(1+r),bsf=(1-r*r)/(2*r),ftf=0.5*(1-r))
def sig(o):
    S={'IR':[h*o['bpfi']+m for h in (1,2,3) for m in (-2,-1,0,1,2)],
       'B':[h*o['bsf']+m*o['ftf'] for h in (1,2,3,4) for m in (-1,0,1)],
       'OR':[h*o['bpfo'] for h in (1,2,3,4)]}
    return S
def tpl(o):
    return {'IR':[o['bpfi'],3*o['bpfi'],o['bpfi']-1,o['bpfi']+1],'B':[2*o['bsf'],4*o['bsf'],o['bsf']],'OR':[o['bpfo'],2*o['bpfo'],3*o['bpfo']]}
for NB,r in [(15,0.17944*np.cos(np.radians(12.3))),(14,1/6),(9,0.3126/1.537),(13,0.2),(20,0.12),(16,0.15)]:
    o=orders(NB,r); S=sig(o); T=tpl(o)
    print(NB,round(r,4),{k:round(v,3) for k,v in o.items()})
    for c,lines in T.items():
        for L in lines:
            hits=[(c2,round(x,3)) for c2 in S if c2!=c for x in S[c2] if abs(x-L)<=0.02*(x+L)]
            print('   ',c,round(L,3),hits)
