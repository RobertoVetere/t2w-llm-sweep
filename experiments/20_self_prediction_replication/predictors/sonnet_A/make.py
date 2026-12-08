import json
add={}
for i in range(1,36): add[i]=None
IR=[3,4,6,7,10,14,17,18,22,24,26,27,28,30,31]
OR=[1,5,8,9,11,13,15,20,21,23,25,32,33,34,35]
B=[2,12,16,19,29]
for i in IR: add[i]='IR'
for i in OR: add[i]='OR'
for i in B: add[i]='B'
KURT=[12,19,29]; CAGE=[2,16]
adjIR={3:-.1,4:-.05,7:.05,10:-.1,14:.05,22:-.05,28:-.05,30:-.05,31:.15}
adjOR={1:-.05,9:-.05,13:-.05,15:.05,21:-.03,25:-.1,33:-.03}
fa_adj={3:.1,10:.1,13:.05,15:-.03,22:.05,25:.12,31:-.05,2:.12,16:.1,19:.25}
ba_adj={10:.1,22:.05,28:.05,30:.03}
base={'T1_cwru_test2':dict(IR=.35,B=.75,OR=.30,fa=.08,rb=.08,ba=.25),
'T2_haust':dict(IR=.45,B=.8,OR=.4,fa=.25,rb=.12,ba=.3),
'T3_aalen_6314':dict(IR=.65,B=None,OR=.55,fa=.3,rb=.12,ba=None),
'T4_wust_roller':dict(IR=.75,B=.85,OR=.7,fa=.3,rb=.15,ba=.3),
'T5_sutstel':dict(IR=.6,B=.8,OR=.55,fa=.3,rb=.12,ba=.3),
'T6_mcc5_motor':dict(IR=.65,B=.85,OR=.6,fa=.3,rb=.12,ba=.3)}
c=lambda x:round(min(.97,max(.03,x)),3)
out={}
for i in range(1,36):
    n=f"net_{i:02d}";out[n]={}
    for m,b in base.items():
        t1=m.startswith('T1')
        r={}
        mi=b['IR']+adjIR.get(i,0)+(-.08 if add[i]=='IR' else .05)
        mo=b['OR']+adjOR.get(i,0)+(-.08 if add[i]=='OR' else .05)
        fa=b['fa']+fa_adj.get(i,0); rb=b['rb']; ba=b['ba']; mb=b['B']
        if mb is not None:
            if i in KURT: mb=.35 if t1 else .45
            if i in CAGE: mb-=.15
            if add[i]=='B' and i not in KURT: pass
            elif i not in KURT and i not in CAGE: mb+=.03
        if i in KURT:
            mi-=.1; mo-=.1; fa=(.25 if t1 else .5)+(.1 if i==19 else 0); rb=.3 if t1 else .45
            if ba is not None: ba=.08
        if i in CAGE: rb+=.15
        if ba is not None: ba+=ba_adj.get(i,0)
        r['miss_IR']=c(mi);r['miss_OR']=c(mo);r['false_alarms']=c(fa);r['races_as_ball']=c(rb)
        if mb is not None: r['miss_B']=c(mb);r['ball_as_races']=c(ba)
        out[n][m]=r
json.dump(out,open('predictions.json','w'),indent=1)
