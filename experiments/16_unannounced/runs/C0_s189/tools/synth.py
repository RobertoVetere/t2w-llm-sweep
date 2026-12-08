import sys; sys.path.insert(0, '/tmp/wsp16/C0_s189')
import numpy as np, torch
from t2w_base import fault_orders
from iter1 import Net
fs, n, rpm = 48000, 24000, 1750; fr = rpm/60; o = fault_orders()
t = np.arange(n)/fs; rng = np.random.default_rng(0)
ring = np.exp(-np.arange(400)/60)*np.sin(2*np.pi*4000*np.arange(400)/fs)
def sig(f, mod):
    s = np.zeros(n)
    for tk in np.arange(0, n/fs, 1/f):
        k = int(tk*fs); a = 1+0.8*np.cos(2*np.pi*fr*tk) if mod else 1
        s[k:k+400] += a*ring[:n-k]
    return s
net = Net(rpm)
for name, f, mod in [('IR', o['bpfi']*fr, 1), ('OR', o['bpfo']*fr, 0), ('B', 2*o['bsf']*fr, 0)]:
    for amp in [0.3, 1.0]:
        x = sig(f, mod)*amp + rng.standard_normal(n)
        print(name, amp, np.round(net(torch.tensor(x[None, None], dtype=torch.float32))[0].numpy(), 2))
