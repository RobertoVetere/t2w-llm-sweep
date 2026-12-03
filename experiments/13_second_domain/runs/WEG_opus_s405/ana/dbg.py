import numpy as np,torch,sys,math
sys.path.insert(0,'.')
import iter1
d=np.load('cases.npz'); X=torch.tensor(d['X'])
n=iter1.Net({'P':1,'rated_slip':0.042}); F=n.features(X)
for i in range(6):
    ms=n.modulation_spectrum(X,F,i); f=float(F['f0'][i])
    Tm,bh,nf=ms['T'],ms['bin_hz'],ms['nfft']
    res=2.5/Tm; o_lo=math.ceil(res/bh); o_hi=int(2*n.slip_max(f)*f/bh)
    off=torch.arange(o_lo,o_hi+1); pl=ms['pooled']; L=pl[(-off)%nf]; U=pl[off]
    D=(L-U).clamp(min=1e-15); j=int(D.argmax())
    dd=ms['d'].abs(); band=(dd>=res)&(dd<=0.5*f); fl=float(torch.median(20*torch.log10(ms['amp'][band])))
    M=max(2,(o_hi-o_lo+1)*bh*Tm); g=20*math.log10(math.sqrt(2*math.log(M))/math.sqrt(2*math.log(2)))+10-iter1.FLOOR_RAYLEIGH_DB
    print(i,'D %.1f at %.2f L %.1f U %.1f floor %.1f gate %.1f M %.1f'%(20*math.log10(D[j]),off[j]*bh,20*math.log10(L[j]),20*math.log10(U[j]),fl,g,M))
print('floors by band upper limit (compensated amp)')
for i in range(6):
    ms=n.modulation_spectrum(X,F,i); f=float(F['f0'][i]); dd=ms['d'].abs(); res=2.5/ms['T']
    print(i,' '.join('%.2f:%.1f'%(q,float(torch.median(20*torch.log10(ms['amp'][(dd>=res)&(dd<=q*f)])))) for q in (0.125,0.25,0.5,0.75)))
print('asym floor: median |L-U| over res..f0/2 offsets')
for i in range(6):
    ms=n.modulation_spectrum(X,F,i); f=float(F['f0'][i]); res=2.5/ms['T']; bh=ms['bin_hz']; nf=ms['nfft']
    off=torch.arange(math.ceil(res/bh),int(0.5*f/bh)); a=ms['amp']
    ad=(a[(-off)%nf]-a[off]).abs()
    print(i,'%.1f'%(20*math.log10(float(ad.median()))), 'p95 %.1f'%(20*math.log10(float(ad.quantile(0.95)))))
