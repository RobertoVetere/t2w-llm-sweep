import numpy as np,torch,sys
sys.path.insert(0,'.')
import t2w_base, iter1, iter2
d=np.load('cases.npz'); X=torch.tensor(d['X']); m={'P':1,'rated_slip':0.042}
for mod in (iter1,iter2):
    print(mod.__name__); print(np.round(mod.Net(m)(X).numpy(),2), mod.Net(m)(X).argmax(1).numpy(), d['y'])
# crop robustness
for c in (50,100,200):
  for mod in (iter1,iter2):
    a=mod.Net(m)(X[:,:,c:]).numpy()[:,1]; b=mod.Net(m)(X[:,:,:-c]).numpy()[:,1]
    print(mod.__name__,'crop',c,'start',np.round(a,2),'end',np.round(b,2))
