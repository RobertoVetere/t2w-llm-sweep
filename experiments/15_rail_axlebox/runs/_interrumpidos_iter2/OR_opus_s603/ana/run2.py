import numpy as np, torch, sys, math
sys.path.insert(0,'/tmp/wsp15/OR_opus_s603')
import t2w_base as tb, iter1, iter2
d=np.load('/tmp/wsp15/OR_opus_s603/cases.npz')
for i in range(6):
    o1=iter1.Net(float(d['rpm'][i]))(torch.tensor(d['X'][i:i+1])); o2=iter2.Net(float(d['rpm'][i]))(torch.tensor(d['X'][i:i+1]))
    print(i,d['y'][i],o1.numpy().round(2),o2.numpy().round(2),o2.argmax(1).item())
fs=48000; t=np.arange(192000)/fs
ring=np.exp(-np.arange(200)/40)*np.sin(2*np.pi*2500*np.arange(200)/fs)
def imp_train(f,amp=None):
    imp=np.zeros(len(t)); tk=np.arange(0,4,1/f); imp[(tk*fs).astype(int)]=1
    return imp
geoms={'sph':(15,0.17944,1.0,math.radians(12.3)),'6205':(9,0.3126,1.537,0.)}
for g,(nb,db,dp,an) in geoms.items():
    tb.NB,tb.DBALL,tb.DPITCH,tb.ANG=nb,db,dp,an
    o=tb.fault_orders(); rng=np.random.default_rng(1)
    for rpm in [200,300,500,800,2000]:
        fr=rpm/60
        for cls,key in [(0,None),(1,'bpfi'),(2,'bsf2'),(3,'bpfo'),(0,'flat')]:
            x=rng.normal(0,1,len(t))
            if key=='flat':
                x+=6*np.convolve(imp_train(fr),ring)[:len(t)]
            elif key:
                f=(2*o['bsf'] if key=='bsf2' else o[key])*fr
                imp=imp_train(f)
                if key=='bpfi': imp*=1+0.8*np.cos(2*np.pi*fr*t)
                x+=3*np.convolve(imp,ring)[:len(t)]
            xx=torch.tensor(x[None,None],dtype=torch.float32)
            a=iter1.Net(rpm)(xx); b=iter2.Net(rpm)(xx)
            print(g,rpm,key,cls,'it1',a.numpy().round(1),a.argmax(1).item(),'it2',b.numpy().round(1),b.argmax(1).item())
