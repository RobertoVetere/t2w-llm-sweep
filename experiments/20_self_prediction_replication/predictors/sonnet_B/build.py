import json, math
def lg(p): return math.log(p/(1-p))
def sg(x): return 1/(1+math.exp(-x))
clip=lambda p:min(0.95,max(0.04,p))
# added class and T1 miss probability of the added detector
added={}
ir={2:.35,4:.3,6:.35,8:.3,9:.3,11:.35,12:.25,14:.3,21:.15,22:.4,24:.5,25:.35,27:.35,30:.15,31:.15}
orr={1:.15,3:.3,7:.4,10:.15,13:.15,15:.15,16:.25,17:.3,20:.15,23:.25,28:.4,29:.15,32:.15,33:.15,35:.12}
bb={5:.5,18:.35,19:.35,26:.35,34:.55}
for k,v in ir.items(): added[k]=('IR',v)
for k,v in orr.items(): added[k]=('OR',v)
for k,v in bb.items(): added[k]=('B',v)
assert len(added)==35
robust={3,7,9,12,16,23,20}; strict={24:.6,4:.3,6:.2,14:.2,22:.2,11:.2}
kurt={18,19,26}; ftf={5,34}; sens={3,12,16,23}
off={'T1_cwru_test2':0,'T2_haust':.4,'T3_aalen_6314':1.0,'T4_wust_roller':.9,'T5_sutstel':1.1,'T6_mcc5_motor':.9}
offB={'T1_cwru_test2':0,'T2_haust':.2,'T3_aalen_6314':0,'T4_wust_roller':.3,'T5_sutstel':.3,'T6_mcc5_motor':.3}
fa0={'T1_cwru_test2':.08,'T2_haust':.12,'T3_aalen_6314':.3,'T4_wust_roller':.3,'T5_sutstel':.3,'T6_mcc5_motor':.3}
out={}
for n in range(1,36):
    cls,p=added[n]; out[f'net_{n:02d}']={}
    for m,o in off.items():
        t1=(m=='T1_cwru_test2')
        adj=0
        if not t1:
            if n in robust: adj-=.3
            adj+=strict.get(n,0)
        r={}
        for c,default in (('IR',.55),('OR',.4),('B',.8)):
            if c=='B' and m.startswith('T3'): continue
            base=p if cls==c else default
            a=adj if cls==c else 0
            if c=='B':
                oo=offB[m]
                if n in kurt: oo=offB[m]+(0 if t1 else .7)
                r['miss_B']=clip(sg(lg(base)+oo+a))
            else:
                r['miss_'+c]=clip(sg(lg(base)+o+a))
        f=fa0[m]
        if n in kurt: f+= .05 if t1 else .15
        if n in ftf: f+=.07
        if n in sens or n==7: f+= .04
        r['false_alarms']=clip(f)
        # races as ball
        if n in kurt: rb=.32 if t1 else .5
        elif n in ftf: rb=.4
        else: rb=.08 if t1 else .14
        r['races_as_ball']=clip(rb)
        if not m.startswith('T3'):
            ba=.25 if t1 else .3
            if n in ftf: ba=.2
            if n in kurt: ba=.28
            if n in sens: ba+=.07
            r['ball_as_races']=clip(ba)
        out[f'net_{n:02d}'][m]=r
json.dump(out,open('predictions.json','w'),indent=1)
print(sum(len(v) for v in out.values()), len(out))
