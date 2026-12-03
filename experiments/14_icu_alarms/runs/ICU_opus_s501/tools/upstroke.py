import sys, numpy as np, torch, math
sys.path.insert(0,'/tmp/wsp14/ICU_opus_s501')
import t2w_base as m
import torch.nn.functional as F
d=np.load('/tmp/wsp14/ICU_opus_s501/cases.npz'); X=torch.tensor(d['X'])
net=m.Net(); fs=250
B,C,N=X.shape
pul=net._bandpass(X[:,2:4].reshape(B*2,1,N),net.lp_pulse).reshape(B,2,N)
dp=(pul[...,1:]-pul[...,:-1])*fs
fw=dp.flip(-1).unfold(-1,750,125).flip(-1)
ref=fw.amax(-1).median(-1).values
k=2*int(round(0.1*fs))+1
mp=F.max_pool1d(dp.reshape(B*2,1,-1),k,1,k//2).reshape(B,2,-1)
pk=(dp>=mp)&(dp>0)
for i in range(B):
  for c in range(2):
    if X[i,c+2].abs().max()==0: continue
    idx=torch.nonzero(pk[i,c]).flatten()
    rel=(dp[i,c,idx]/ref[i,c]).numpy()
    t=(idx.numpy()+1)/fs
    s=rel>0.2
    print(i,c,'ref',float(ref[i,c]))
    print('   ',' '.join(f'{a:.2f}:{b:.2f}' for a,b in zip(t[s],rel[s]) if a>9))
