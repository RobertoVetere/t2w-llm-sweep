import numpy as np
import t2w_base as tb
import iter1

g1 = iter1.Net(1750.0).gather.weight.numpy()
db, dp = tb.DBALL, tb.DPITCH
tb.DBALL, tb.DPITCH = 0.35, 1.6                       # hypothetical geometry
g2 = iter1.Net(1750.0).gather.weight.numpy()
tb.DBALL, tb.DPITCH = db, dp                          # restore
print("gather matrix differs under new geometry:", not np.array_equal(g1, g2))

# and the OR slot (rows 7*S..9*S-1... just show OR part) actually moved:
S = iter1.Net(1750.0).S
fr = 1750 / 60.0
o_new = tb.fault_orders()
for lab, ord_ in [("bpfo", o_new["bpfo"]), ("2bpfo", 2 * o_new["bpfo"])]:
    f0 = ord_ * fr
    print(f"{lab}: f0 = {f0:.2f} Hz (was 104.58 / 209.16)")
