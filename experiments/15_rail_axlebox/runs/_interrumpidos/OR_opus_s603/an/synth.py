import numpy as np, torch, math, sys, importlib
sys.path.insert(0,'/tmp/wsp15/OR_opus_s603')
import t2w_base
FS=48000; N=192000
def sim(kind, rpm, amp, rng, fres=3000):
    o=t2w_base.fault_orders(); fr=rpm/60; t=np.arange(N)/FS
    x=rng.normal(0,1,N)*1.0
    x+=0.5*np.sin(2*np.pi*fr*t)+0.3*np.sin(2*np.pi*3*fr*t)
    if kind=='N': return x
    f={'IR':o['bpfi'],'B':2*o['bsf'],'OR':o['bpfo']}[kind]*fr*(1+rng.normal(0,0.003))
    T=1/f; times=np.arange(rng.uniform(0,T),N/FS,T); times=times+rng.normal(0,0.005*T,size=len(times))
    imp=np.zeros(N)
    for tk in times:
        i=int(tk*FS)
        if i>=N: continue
        if kind=='IR': a=max(0,np.cos(2*np.pi*fr*tk))**1.5
        elif kind=='B': a=max(0,np.cos(2*np.pi*o['ftf']*fr*tk))**1.5
        else: a=1
        imp[i]+=a*rng.uniform(0.8,1.2)
    L=int(0.004*FS); tt=np.arange(L)/FS
    h=np.exp(-tt*2*np.pi*fres*0.03)*np.sin(2*np.pi*fres*tt)
    return x+amp*np.convolve(imp,h)[:N]
def run(geom, rpms, amps, nrep=4, fres=3000):
    t2w_base.NB,t2w_base.DBALL,t2w_base.DPITCH,t2w_base.ANG=geom
    import iter1; importlib.reload(iter1)
    rng=np.random.default_rng(0)
    for rpm in rpms:
        net=iter1.Net(rpm); v1=t2w_base.Net(rpm)
        for kind in ['N','IR','B','OR']:
            for amp in (amps if kind!='N' else [0]):
                X=torch.tensor(np.stack([sim(kind,rpm,amp,rng,fres) for _ in range(nrep)])[:,None].astype(np.float32))
                p=net(X).argmax(1).tolist(); pv=v1(X).argmax(1).tolist()
                print(rpm,kind,amp,'iter1',p,'v1',pv)
if __name__=='__main__':
    print('FAG spherical'); run((15,0.17944,1.0,math.radians(12.3)),[200,500,2000],[1.0,3.0])
    print('6205 ball'); run((9,0.3126,1.537,0.0),[200,1000,2000],[1.0,3.0],fres=6000)
