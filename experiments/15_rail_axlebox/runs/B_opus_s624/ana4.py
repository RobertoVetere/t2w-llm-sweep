import numpy as np, scipy.signal as ss, t2w_base as tb
d=np.load('cases.npz'); X=d['X'][:,0].astype(float); o=tb.fault_orders()
fs=48000; fr=500/60
for i in [0,1,3]:
  for lo,hi in [(2000,5000),(5000,9000),(9000,14000)]:
    b,a=ss.butter(4,[lo,hi],'band',fs=fs); e=np.abs(ss.hilbert(ss.filtfilt(b,a,X[i])))
    e=e-e.mean(); N=len(e)*8; E=np.abs(np.fft.rfft(e*np.hanning(len(e)),N)); fe=np.fft.rfftfreq(N,1/fs)
    med=np.median(E[(fe>0.2*fr)&(fe<12*fr)])
    def pk(f0,w=1.0):
      m=np.abs(fe-f0)<=w; k=np.argmax(E[m]); return fe[m][k],E[m][k]/med
    s=[]
    for name,f0 in [('ftf',o['ftf']*fr),('2ftf',2*o['ftf']*fr),('bpfo',o['bpfo']*fr),('bpfo-ftf',(o['bpfo']-o['ftf'])*fr),('bpfo+ftf',(o['bpfo']+o['ftf'])*fr),('2bpfo',2*o['bpfo']*fr),('bsf',o['bsf']*fr),('2bsf',2*o['bsf']*fr)]:
      f,r=pk(f0,0.6); s.append('%s %.2f:%.1f'%(name,f,r))
    print(i,lo,' | '.join(s))
# time-domain: impulse timing in case 0 band 5-9k
b,a=ss.butter(4,[5000,9000],'band',fs=fs); e=np.abs(ss.hilbert(ss.filtfilt(b,a,X[0])))
el=ss.decimate(e,32); # 1500 Hz
seg=int(1500/(o['ftf']*fr))
print('ftf period samples',seg)
# fold by cage period
n=len(el)//seg; F=el[:n*seg].reshape(n,seg).mean(0)
print('cage-fold envelope (20 bins):',np.round(F.reshape(20,-1).mean(1)/F.mean(),2))
seg2=int(1500/fr); n=len(el)//seg2; F=el[:n*seg2].reshape(n,seg2).mean(0)
print('shaft-fold:',np.round(F[:seg2//20*20].reshape(20,-1).mean(1)/F.mean(),2))
