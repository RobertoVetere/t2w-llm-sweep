from env import *
for i in [0,1]:
  for lo,hi in [(1000,3000),(6000,10000)]:
    f,S=envspec(X[i],lo,hi); m=(f>1)&(f<200); med=np.median(S[m])
    from scipy.signal import find_peaks
    idx=m.nonzero()[0]; p,_=find_peaks(S[idx],height=3*med)
    print(i,lo,hi,[('%.2f'%f[idx[j]],'%.2fx'%(f[idx[j]]/fr),'%.1f'%(S[idx[j]]/med)) for j in p])
