from env import *
from scipy.signal import butter,sosfiltfilt
# For each band: envelope; compute BPFO-comb amplitude and 2BSF-comb in sliding windows and see modulation vs cage phase
ftf=o['ftf']*fr
for i in [0,1,2]:
  for lo,hi in bands:
    sos=butter(4,[lo,hi],'bandpass',fs=48000,output='sos'); y=np.abs(sosfiltfilt(sos,X[i]))
    e=y.reshape(-1,32).mean(1); fe=1500; t=np.arange(len(e))/fe
    # demodulate at BPFO (slipped) fundamental
    for name,f0 in [('bpfo',6.15*fr),('2bsf',2*o['bsf']*fr*0.995)]:
        z=e*np.exp(-2j*np.pi*f0*t)
        # lowpass via moving average over 1/f0*4
        L=int(fe*0.25); a=np.abs(np.convolve(z,np.ones(L)/L,'same'))
        A=np.abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),len(a)*4)); ff=np.fft.rfftfreq(len(a)*4,1/fe)
        m=(ff>0.5)&(ff<10); med=np.median(A[m]); w=np.abs(ff-ftf)<0.3
        print(i,lo,name,'mean amp %.4g  FTF-mod line %.1fx  cv %.2f'%(a.mean(),A[w].max()/med,a.std()/a.mean()))
