import numpy as np, torch, sys, importlib
import t2w_base as tb
m=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'iter1')
d=np.load('cases.npz'); X=torch.tensor(d['X'])
for i in range(6):
    net=m.Net(float(d['rpm'][i]))
    o,s=net(X[i:i+1],return_scores=True)
    print(i,d['y'][i],o.argmax(1).item(),np.round(o[0].numpy(),2))
# robustness: other speeds on synthetic noise and on healthy cases treated at other rpm (shift template)
for rpm in [200,300,800,1200,2000]:
    net=m.Net(rpm); o=net(X); print(rpm,o.argmax(1).tolist(),np.round(o[:,1:].max(1).values.numpy(),2))
