"""Check: does Net(rpm) crash when a template harmonic leaves the 5..600 Hz
envelope grid? (2xBPFI = 10.830 order leaves the grid above ~3325 rpm;
v1's 4xBSF = 9.426 order leaves it above ~3820 rpm.)"""
import numpy as np
import torch
import t2w_base as T
import iter1

o = T.fault_orders()
print("grid: FGRID =", T.FGRID[0], "..", T.FGRID[-1], "Hz")
for name, order in [("2BPFI", 2 * o['bpfi']), ("1BPFI", o['bpfi']),
                    ("4BSF", 4 * o['bsf']), ("2BPFO", 2 * o['bpfo'])]:
    # rpm at which order*fr = 599 Hz
    print(f"  {name:6s} (order {order:6.3f}) leaves grid above rpm ~= {60 * 599 / order:7.0f}")

for mod, tag in [(iter1, "iter1"), (T, "v1")]:
    cls = mod.Net if tag == "iter1" else mod.HandNet
    for rpm in (3300.0, 3350.0, 3600.0, 3900.0, 4200.0, 5000.0, 8000.0):
        try:
            net = cls(rpm)
            out = net(torch.zeros(1, 1, T.WIN))[0]
            print(f"{tag:5s} rpm={rpm:6.0f}: OK   logits " + " ".join(f"{v:6.2f}" for v in out.tolist()))
        except Exception as ex:
            print(f"{tag:5s} rpm={rpm:6.0f}: CRASH {type(ex).__name__}: {ex}")
