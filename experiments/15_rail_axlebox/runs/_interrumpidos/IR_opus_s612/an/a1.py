import numpy as np, scipy.signal as ss
import t2w_base as b
d=np.load('cases.npz'); X=d['X'][:,0].astype(np.float64); rpm=d['rpm']
o=b.fault_orders(); fs=48000
bands=[(500,2000),(1000,3000),(2000,5000),(3000,6000),(5000,10000),(6000,10000),(10000,16000),(16000,22000)]
def env_spec(x,lo,hi):
    sos=ss.butter(4,[lo,hi],'bandpass',fs=fs,output='sos'); y=np.abs(ss.sosfiltfilt(sos,x))
    y=y.reshape(-1,16).mean(1); y=y-y.mean(); fe=fs/16
    S=np.abs(np.fft.rfft(y*np.hanning(len(y))))**2; f=np.fft.rfftfreq(len(y),1/fe); return f,S
def ratio(f,S,f0,tol):
    m=np.abs(f-f0)<=tol; bg=np.median(S[(np.abs(f-f0)<max(10*tol,8))]); return S[m].max()/bg
for i in range(6):
    fr=rpm[i]/60
    print('case',i,d['y'][i])
    for lo,hi in bands:
        f,S=env_spec(X[i],lo,hi)
        lines={'1x':fr,'2x':2*fr,'I':o['bpfi']*fr,'I-1':(o['bpfi']-1)*fr,'I+1':(o['bpfi']+1)*fr,'2I':2*o['bpfi']*fr,'3I':3*o['bpfi']*fr,'O':o['bpfo']*fr,'2O':2*o['bpfo']*fr,'2B':2*o['bsf']*fr,'B':o['bsf']*fr,'4B':4*o['bsf']*fr}
        print(f'  {lo:5d}-{hi:5d}',' '.join(f'{k}:{ratio(f,S,v,0.012*v+0.3):5.1f}' for k,v in lines.items()))
