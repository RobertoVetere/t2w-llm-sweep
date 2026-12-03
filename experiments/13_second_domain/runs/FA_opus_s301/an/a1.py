import numpy as np, torch, sys
sys.path.insert(0,'/tmp/wsp13/FA_opus_s301')
import t2w_base as tb
d=np.load('cases.npz'); X=d['X']; print(d['rpm'])
net=tb.Net({'P':1,'rated_slip':0.04})
x=torch.tensor(X)
f=net.features(x)
for i in range(6):
    fr=f['f0'][i].item(); print('case',i,'f0',fr,'floor',net.floor_db(f,i).item())
    r=f['rel_db'][i].numpy(); bh=f['bin_hz']
    fr_axis=np.arange(len(r))*bh
    # top peaks in 0-200 Hz
    m=(fr_axis<170)
    from scipy.signal import find_peaks
    pk,_=find_peaks(r[m],distance=int(0.2/bh))
    pk=pk[np.argsort(r[pk])[::-1][:25]]
    for p in sorted(pk): print('  %.3f Hz %.1f dB  (%.4f f)'%(fr_axis[p],r[p],fr_axis[p]/fr))
print(net(x))
print(net(x[:,:1]))
