import numpy as np, sys
d=np.load('cases.npz'); X=d['X']
fs=3200; N=3200; nfft=1<<16
beta=0.12438*76.3
w=np.kaiser(N+1,beta)[:-1]
S=[]
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean()
    m=np.abs(np.fft.rfft(x*w,nfft)); f=np.arange(len(m))*fs/nfft
    k=np.argmax(m[(f>10)&(f<75)])+np.searchsorted(f,10)
    S.append(20*np.log10(m/m[k]+1e-15))
S=np.array(S)
lo,hi=float(sys.argv[1]),float(sys.argv[2]); step=float(sys.argv[3])
for fq in np.arange(lo,hi,step):
    j=int(round(fq*nfft/fs)); jj=slice(max(0,j-int(step/2*nfft/fs)),j+int(step/2*nfft/fs)+1)#(step/2*nfft/fs),j+int(step/2*nfft/fs)+1)
    print(f'{fq:7.2f}',' '.join(f'{S[i][jj].max():6.1f}' for i in range(6)))
