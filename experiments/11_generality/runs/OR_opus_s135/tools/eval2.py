import sys; sys.path.insert(0,'/tmp/wsp11/OR_opus_s135')
import numpy as np, torch
import iter2, iter1
d=np.load('/tmp/wsp11/OR_opus_s135/cases.npz')
for r in [1730,1750,1772,1797]:
    a=iter2.Net(r).state_dict(); b=iter1.Net(r).state_dict()
    print(r, iter2.Net(r).or_lines, all(torch.equal(a[k],b[k]) for k in a))
for i in range(6):
    x=torch.tensor(d['X'][i]).view(1,1,-1); r=int(d['rpm'][i])
    o=iter2.Net(r)(x)[0].numpy()
    print(i,d['y'][i],np.round(o,2),o.argmax())
# transfer demo: fan-end SKF 6203 geometry (only to exercise the rule)
import t2w_base
t2w_base.NB,t2w_base.DBALL,t2w_base.DPITCH=8,0.2656,1.122
print('6203',t2w_base.fault_orders())
for r in [1730,1797]: print(r, iter2.or_template(r/60))
