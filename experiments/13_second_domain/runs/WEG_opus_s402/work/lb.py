import numpy as np,sys
d=np.load('/tmp/wsp13/WEG_opus_s402/cases.npz'); X=d['X']
fs=3200;N=3200;nfft=1<<16
beta=float(sys.argv[1])
w=np.kaiser(N+1,beta)[:-1]
S=[]
for i in range(6):
    x=X[i,0].astype(float); x-=x.mean()
    m=np.abs(np.fft.rfft(x*w,nfft)); f=np.arange(len(m))*fs/nfft
    S.append(20*np.log10(m/m.max()+1e-15))
S=np.array(S)
print('mainlobe half bins',np.sqrt(1+(beta/np.pi)**2))
for fq in np.arange(float(sys.argv[2]),float(sys.argv[3]),0.25):
    j=int(round(fq*nfft/fs)); h=int(0.125*nfft/fs)
    print(f'{fq:6.2f}',' '.join(f'{S[i][j-h:j+h+1].max():6.1f}' for i in range(6)))
