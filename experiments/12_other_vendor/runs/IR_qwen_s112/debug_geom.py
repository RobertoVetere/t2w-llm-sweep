import numpy as np, t2w_base as tb, iter1

saved = (tb.DBALL, tb.DPITCH, tb.NB, tb.ANG)
tb.DBALL, tb.DPITCH, tb.NB, tb.ANG = 0.4, 1.8, 11, 0.1
o2 = tb.fault_orders()
print("bpfi", o2["bpfi"])
n2 = iter1.Net(1730)
fr = 1730 / 60.0
print("S =", n2.S, "nh =", n2.nh)
G = n2.gather.weight.numpy()
tpl = iter1.templates()
print("tpl IR:", tpl["IR"])
s = 0
for c in ["IR", "B", "OR"]:
    for mult, wt in tpl[c]:
        f0 = mult * fr
        tol = 0.01 * f0 + 1.0
        idx = np.where(np.abs(tb.FGRID - f0) <= tol)[0]
        print(f"  {c} {mult:.4f}x f0={f0:8.2f} tol={tol:5.2f} idx={tb.FGRID[idx[0]]:.0f}..{tb.FGRID[idx[-1]]:.0f} (n={len(idx)})")
        cols = sorted({int(r.argmax()) for r in G[s * n2.S:(s + 1) * n2.S]})
        print(f"      -> G group {s} cols: {cols}")
        s += 1
tb.DBALL, tb.DPITCH, tb.NB, tb.ANG = saved
