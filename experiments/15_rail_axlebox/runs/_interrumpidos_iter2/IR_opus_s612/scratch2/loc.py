import sys; sys.path.insert(0,'/tmp/wsp15/IR_opus_s612')
import numpy as np, t2w_base as t
d=np.load('/tmp/wsp15/IR_opus_s612/cases.npz'); X=d['X']
o=t.fault_orders(); fr=500/60; fs=48000; N=192000
f=np.fft.rfftfreq(N,1/fs); Xf=np.fft.rfft(X[:,0].astype(float),axis=1)
m=((f>3000)&(f<8000)).astype(float)*2
pad=8
for i in range(6):
    env=np.abs(np.fft.ifft(np.concatenate([Xf[i]*m,np.zeros(N-len(f))])))
    env-=env.mean()
    E=np.abs(np.fft.rfft(env*np.hanning(N),n=N*pad)); fe=np.fft.rfftfreq(N*pad,1/fs)
    def loc(fq,tol):
        mm=np.abs(fe-fq)<tol; j=np.argmax(E[mm]); return fe[mm][j], E[mm][j]
    med=np.median(E[(fe>2)&(fe<120)])
    out=[]
    for name,fq in [('1x',fr),('2x',2*fr),('3x',3*fr),('bpfi',o['bpfi']*fr),('2bpfi',2*o['bpfi']*fr),('b-1',(o['bpfi']-1)*fr),('b+1',(o['bpfi']+1)*fr),('3bpfi',3*o['bpfi']*fr)]:
        a,b=loc(fq,0.04*fq+0.5); out.append('%s %.3f(%.4fx) %.1f'%(name,a,a/fr,b/med))
    print(i,' | '.join(out))
