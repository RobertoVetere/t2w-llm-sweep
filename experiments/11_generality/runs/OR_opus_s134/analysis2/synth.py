# Analysis only: synthetic IR / B / OR impulse trains (physics model) added to healthy windows,
# to check that iter1 keeps IR and B behaviour and detects OR across speeds.
import sys; sys.path.insert(0, '/tmp/wsp11/OR_opus_s134')
import numpy as np, torch, t2w_base as b
from iter1 import Net
d = np.load('/tmp/wsp11/OR_opus_s134/cases.npz'); X, y, r = d['X'], d['y'], d['rpm']
o = b.fault_orders(); fs = 48000; t = np.arange(24000) / fs
rng = np.random.default_rng(0)
def train(fr, order, mod=None, fn=3500, amp=1.0, jitter=0.01):
    f = order * fr; s = np.zeros_like(t); T = 1 / f; tk = rng.uniform(0, T)
    while tk < t[-1]:
        a = amp * (1 if mod is None else (1 + np.cos(2*np.pi*mod*tk)) / 2)
        m = t >= tk; dt = t[m] - tk
        s[m] += a * np.exp(-dt * 800) * np.sin(2*np.pi*fn*dt)
        tk += T * (1 + jitter * rng.standard_normal())
    return s
res = {}
for cls, order, modf in [('IR', o['bpfi'], 1.0), ('B', o['bsf'], o['ftf']), ('OR', o['bpfo'], None)]:
    for amp in (1.0, 3.0):
        for rpm_true_err in (0.0, 0.01, -0.01):
            preds = []
            for i in range(1, 6):
                fr = r[i] / 60 * (1 + rpm_true_err)
                order_eff = 2*order if cls=='B' else order   # ball hits both races -> 2xBSF
                s = X[i] + train(fr, order_eff, None if modf is None else modf*fr, amp=amp).astype(np.float32)
                out,sc=Net(float(r[i]))(torch.tensor(s[None,None],dtype=torch.float32),return_scores=True); preds.append(b.CLASSES[int(out[0].argmax())]+str(sc[0].numpy().round(1)))
            print(cls, amp, rpm_true_err, preds)
