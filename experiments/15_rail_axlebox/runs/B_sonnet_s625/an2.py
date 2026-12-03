import numpy as np, t2w_base as t
from scipy.signal import butter,sosfiltfilt,hilbert
d=np.load('cases.npz');X=d['X'][:,0];rpm=d['rpm']
o=t.fault_orders();fs=48000;fr=rpm[0]/60
sos=butter(4,(6000,10000),btype='band',fs=fs,output='sos')
for i in range(6):
    e=np.abs(hilbert(sosfiltfilt(sos,X[i])));e=e[::16];e=e-e.mean()
    n=len(e);S=np.abs(np.fft.rfft(e*np.hanning(n)))/n;f=np.fft.rfftfreq(n,16/fs)
    med=np.median(S[(f>3)&(f<150)])
    print(i,'top peaks <130Hz')
    m=(f>3)&(f<130);idx=np.where(m)[0]
    top=idx[np.argsort(S[idx])[::-1]]
    sel=[];
    for j in top:
        if all(abs(f[j]-f[k])>0.8 for k in sel): sel.append(j)
        if len(sel)>=10:break
    print(' '.join(f"{f[j]:.2f}Hz({f[j]/fr:.3f}x,{S[j]/med:.1f})" for j in sel))
    if i==0:
        for h in [o['bpfo'],2*o['bpfo'],3*o['bpfo']]:
            print('harm',h)
            for k in range(-3,4):
                ff=h*fr+k*o['ftf']*fr; m=np.abs(f-ff)<0.3; print(' ',k,'ftf',f"{ff:.2f}",f"{S[m].max()/med:.1f}")
            for k in (-2,-1,1,2):
                ff=h*fr+k*fr; m=np.abs(f-ff)<0.3; print(' ',k,'shaft',f"{ff:.2f}",f"{S[m].max()/med:.1f}")
