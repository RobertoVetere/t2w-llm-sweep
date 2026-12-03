import sys; sys.path.insert(0,'/tmp/wsp15/B_opus_s623')
import numpy as np, torch, iter1
d=np.load('/tmp/wsp15/B_opus_s623/cases.npz')
net=iter1.Net(500.)
print(net.nl, [ (n,len(v)) for n,v in []])
for i in range(6):
    r=net.envelope_spectrum(torch.tensor(d['X'][i:i+1]))
    H=len(net.slips)
    g=r.index_select(-1,net.idx).view(1,net.K,H,net.nl,3).max(-1).values[0]  # K,H,nl
    gm=g.max(1).values  # K, nl : best over slips per line
    print('case',i)
    for k in range(net.K): print('  ',' '.join(f'{v:4.1f}' for v in gm[k].tolist()))
