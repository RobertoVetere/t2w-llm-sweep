"""Edge-case synthetic checks for icu_v1.Net (formula-generated signals only)."""
import numpy as np, torch
from icu_v1 import Net
import synth_test as st
FS=250; net=Net().eval(); rng=np.random.default_rng(5)
def run(name, xs, want):
    X=torch.tensor(np.stack(xs),dtype=torch.float32)
    with torch.no_grad(): o=net(X)
    s=(o[:,1]-o[:,0]).numpy()
    print(f"{name:28s} want={'VT' if want else 'FA'} correct={np.mean((s>0)==want):.2f} med={np.median(s):+.2f} finite={np.isfinite(s).all()}")
def rec(N, pre_kind, vt_len, vt_rate, poly=False, pulse_drop=0.3, rr_jit=0.02):
    T=N/FS; t=np.arange(N)/FS; hr=rng.uniform(60,90); tv=T-vt_len
    sb=st.beat_times(0.2,tv,60/hr,0.03,rng); vb=st.beat_times(tv,T+0.3,60/vt_rate,rr_jit,rng)
    e=st.ecg_from(t,sb,pre_kind,1,60/hr)
    for i,b in enumerate(vb):
        a = (0.6+0.4*np.sin(2*np.pi*i/7)) if poly else 1.0
        sgn = np.sign(np.sin(2*np.pi*i/7)+1e-3) if poly else 1.0
        e += a*sgn*st.ecg_from(t,[b],"vt",1,60/vt_rate)
    e += 0.03*rng.standard_normal(N)
    beats=np.concatenate([sb,vb]); amps=np.concatenate([np.ones(len(sb)),pulse_drop*np.ones(len(vb))])
    abp=70+40*st.pulse_from(t,beats,amps,0.18)
    return np.stack([e, 0*e, 0*e, abp])
for N in (1250,4000):
    run(f"5-beat run 150bpm N={N}", [rec(N,"sinus",5*0.4+0.1,150) for _ in range(20)], True)
    run(f"polymorphic VT N={N}", [rec(N,"sinus",4,rng.uniform(180,250),poly=True,rr_jit=0.06) for _ in range(20)], True)
    run(f"VT after slow BBB N={N}", [rec(N,"bbb",4,rng.uniform(150,220)) for _ in range(20)], True)
    run(f"perfusing VT (pulse 90%) N={N}", [rec(N,"sinus",4,rng.uniform(130,180),pulse_drop=0.9) for _ in range(20)], True)
run("sustained VT whole 16s", [rec(4000,"sinus",16,180) for _ in range(10)], True)
z=np.zeros((4,4000)); run("all zeros", [z], False)
c=np.ones((4,4000))*5; run("constant channels", [c], False)
n=np.stack([rng.standard_normal((4,4000)) for _ in range(10)]); run("white noise all channels", list(n), False)
