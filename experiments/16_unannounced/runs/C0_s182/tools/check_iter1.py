import sys; sys.path.insert(0, '/tmp/wsp16/C0_s182')
import numpy as np, torch
from iter1 import Net, templates
from t2w_base import HandNet, fault_orders, FS
d = np.load('/tmp/wsp16/C0_s182/cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']
for i in range(len(X)):
    x = torch.tensor(X[i][None, None])
    o1 = HandNet(int(rpm[i]))(x)[0].numpy(); o = Net(int(rpm[i]))(x)[0].numpy()
    print(i, y[i], 'v1', o1.round(2), 'iter1', o.round(2), 'pred', o.argmax())
# slot collision check
o = fault_orders(); t = templates()
fr = 1730/60
allf = [(c, m*fr) for c in t for m, _ in t[c]]
for a in range(len(allf)):
    for b in range(a+1, len(allf)):
        (c1, f1), (c2, f2) = allf[a], allf[b]
        if c1 != c2 and abs(f1-f2) <= 0.01*f1+1+0.01*f2+1: print('COLLISION', c1, f1, c2, f2)
# synthetic faults: decaying 3.5 kHz resonance impacts at fault rate, added to healthy window
rng = np.random.default_rng(0)
def synth(rate_order, fr, amp, mod=False):
    n = np.arange(24000); t = n/FS; s = np.zeros(24000)
    T = 1/(rate_order*fr); k = 0
    while k*T < 0.5:
        t0 = k*T + rng.normal(0, 0.01*T); i0 = int(t0*FS)
        a = amp*(1+0.8*np.cos(2*np.pi*fr*t0)) if mod else amp
        tt = t[i0:]-t[i0]; s[i0:] += a*np.exp(-800*tt)*np.sin(2*np.pi*3500*tt); k += 1
    return s.astype(np.float32)
for name, ordr, mod in [('IR', o['bpfi'], True), ('OR', o['bpfo'], False), ('B', 2*o['bsf'], True)]:
    for amp in [0.05, 0.1, 0.3]:
        preds = []
        for i in range(5):
            fr = rpm[i]/60
            x = torch.tensor((X[i] + synth(ordr, fr, amp, mod))[None, None])
            preds.append(int(Net(int(rpm[i]))(x).argmax()))
        print(name, amp, preds)
