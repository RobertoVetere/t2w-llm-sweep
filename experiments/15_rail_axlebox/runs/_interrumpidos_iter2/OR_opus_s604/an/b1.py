import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp15/OR_opus_s604')
import iter1
d=np.load('/tmp/wsp15/OR_opus_s604/cases.npz'); X=torch.tensor(d['X'])
for e in [-0.06,-0.04,-0.03,-0.02,-0.01,0,0.01,0.02,0.03,0.04,0.06]:
    net=iter1.Net(500*(1+e)); o=net(X).numpy()
    print('%+.2f'%e, np.round(o[0],2), 'healthy max fault %.2f'%o[1:,1:].max())
