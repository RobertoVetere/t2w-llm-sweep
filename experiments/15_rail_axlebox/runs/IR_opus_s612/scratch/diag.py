import sys;sys.path.insert(0,'.')
import iter1,numpy as np,torch,math
d=np.load('cases.npz');X=torch.tensor(d['X'])
r=float(sys.argv[1]); c=sys.argv[2]
n=iter1.Net(r)
E,Em=n.envelope_spectra(X[1:])
idx=torch.as_tensor(n.idx[c]); bg=torch.as_tensor(n.bg_idx[c])
med=E[...,bg].median(-1).values
A=Em[...,idx]/med.unsqueeze(2)
e=(math.log(2)*A**2-math.log(3)).clamp(0,n.cap[c])
tot=e.sum(-1)
for i in range(5):
  k,s=np.unravel_index(int(tot[i].argmax()),tot[i].shape)
  print(i,'band',k,'s',s,'A',A[i,k,s].numpy().round(1),'freqs',(idx[s].numpy()*0.25), 'tot',tot[i,k,s].item())
print(n.lines[c], n.cap[c])
