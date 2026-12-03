import numpy as np,torch,sys,math
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
n=iter1.Net({'P':1,'rated_slip':0.042}); F=n.features(X)
FS=3200
for i in range(6):
    f=float(F['f0'][i]); x=X[i,0].double().numpy(); x=x-x.mean(); N=len(x)
    w=np.kaiser(N,9.49); nf=1<<18; S=np.abs(np.fft.rfft(x*w,nf)); df=FS/nf
    A1=S[int(round(f/df))]
    out=[]
    for h in (1,2,3,4,5,7):
        lo,hi=int((h*f-3)/df),int((h*f+3)/df)
        k=lo+np.argmax(S[lo:hi]); 
        # -3dB width
        pk=S[k]; j1=k
        while S[j1]>pk/1.4142: j1-=1
        j2=k
        while S[j2]>pk/1.4142: j2+=1
        out.append('h%d off %+.2f w3 %.2f %.1f'%(h,k*df-h*f,(j2-j1)*df,20*np.log10(pk/A1)))
    print(i,d['y'][i],' | '.join(out))
