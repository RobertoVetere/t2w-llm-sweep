from env import *
o=t.fault_orders()
fam={'ftf':[o['ftf'],2*o['ftf']],
 'B':[2*o['bsf'],4*o['bsf'],2*o['bsf']-o['ftf'],2*o['bsf']+o['ftf'],o['bsf']],
 'OR':[o['bpfo'],2*o['bpfo'],3*o['bpfo']],
 'IR':[o['bpfi'],2*o['bpfi'],o['bpfi']-1,o['bpfi']+1]}
for i in range(6):
    out=[]
    for lo,hi in bands:
        f,S=envspec(X[i],lo,hi); m=(f>1)&(f<30*fr); S=S/np.median(S[m])
        r=[]
        for k,v in fam.items():
            r.append(k+':'+','.join('%.1f'%S[np.abs(f-x*fr)<=0.015*x*fr+0.25].max() for x in v))
        out.append(' '.join(r))
    print(i); print('\n'.join('   '+s for s in out))
