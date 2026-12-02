# Synthetic OR (impacts at BPFO, unmodulated or weakly fr-modulated) and IR (impacts at BPFI, AM at fr) probes.
import numpy as np, torch, sys, importlib
from t2w_base import fault_orders, HandNet
from synth_b import sig
mod = importlib.import_module(sys.argv[1])
o = fault_orders()
for kind, rate, mo, ms in [('OR', o['bpfo'], 1.0, (0.0, 0.3)), ('IR', o['bpfi'], 1.0, (0.5, 1.0)), ('B', 2*o['bsf'], o['ftf'], (1.0,))]:
  for rpm in (1730, 1797):
    for m in ms:
      for amp in (0.15, 0.3, 1.0):
        x = torch.tensor(sig(rpm, rate, mo, m, amp))[None, None]
        out = mod.Net(rpm)(x)[0].numpy().round(2)
        print(kind, rpm, m, amp, out, ['N','IR','B','OR'][out.argmax()])
