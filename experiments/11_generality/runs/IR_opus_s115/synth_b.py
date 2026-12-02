# Synthetic ball-fault signals (impacts at 2xBSF, amplitude-modulated at the cage rate FTF) to probe B->IR leakage.
import numpy as np, torch, sys, importlib
from t2w_base import fault_orders, HandNet, FS, WIN
mod = importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'iter1')
o = fault_orders(); rng = np.random.default_rng(0)
def sig(rpm, rate_order, mod_order, m, amp=1.0, fres=2500, noise=1.0):
    fr = rpm/60; t = np.arange(WIN)/FS; x = rng.normal(0, noise, WIN)
    T = 1/(rate_order*fr); tk = np.arange(rng.uniform(0,T), WIN/FS, T)
    ring = np.exp(-800*np.arange(400)/FS)*np.sin(2*np.pi*fres*np.arange(400)/FS)
    for tt in tk:
        a = amp*(1+m*np.cos(2*np.pi*mod_order*fr*tt))
        i = int(tt*FS); n = min(400, WIN-i); x[i:i+n] += a*ring[:n]*8
    return x.astype(np.float32)
for rpm in (1730,1750,1772,1797):
  for m in (0.0,0.5,1.0):
    for amp in (0.3,1.0):
      x = torch.tensor(sig(rpm, 2*o['bsf'], o['ftf'], m, amp))[None,None]
      out = mod.Net(rpm)(x)[0].numpy().round(2); v = HandNet(rpm)(x)[0].numpy().round(2)
      print(rpm, m, amp, 'net', out, 'v1', v, 'pred', ['N','IR','B','OR'][out.argmax()])
