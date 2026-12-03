"""Analysis tool (NOT part of the deliverable): inspect the 6 case windows with the
v1 pipeline to see the z-scored envelope values at all fault-characteristic slots,
including candidate OR slots, and to confirm v1's logits."""
import numpy as np
import torch, torch.nn as nn
import t2w_base as T
from t2w_base import HandNet, fault_orders, templates

d = np.load('cases.npz')
X, y, rpm = d['X'], d['y'], d['rpm']

o = fault_orders()
tpl = dict(templates())
# candidate OR template: impact repetition rate BPFO, its 2nd harmonic,
# and +-1 shaft-order sidebands (load modulation of a stationary fault)
tpl['OR'] = [(o['bpfo'], 1.0), (2 * o['bpfo'], 1.0),
             (o['bpfo'] - 1.0, 0.5), (o['bpfo'] + 1.0, 0.5)]

K = len(T.BANDS)

def slotmax_z(zs, mult, rp):
    """max z over the tolerance window of mult*fr, over all bands (like v1 gather+slotmax)."""
    f0 = mult * rp / 60.0
    tol = 0.01 * f0 + 1.0
    idx = np.where(np.abs(T.FGRID - f0) <= tol)[0]
    if len(idx) == 0:
        idx = np.array([int(np.argmin(np.abs(T.FGRID - f0)))])
    best, bk = -9.0, -1
    for k in range(K):
        v = float(zs[k, idx].max())
        if v > best:
            best, bk = v, k
    return best, bk, f0

print("fault orders:", {k: round(v, 4) for k, v in o.items()})
for i in range(len(y)):
    rp = float(rpm[i])
    net = HandNet(rp)
    x = torch.tensor(X[i:i+1], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        out, sc = net(x, return_scores=True)
        yv = torch.relu(net.fb(x))
        e = net.pool(net.absum(yv))
        z = torch.relu(net.fourier(e))
        B_, K_, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B_ * K_, 1, -1), T.NPH, T.NPH).view(B_, K_, net.F)
        zs = net.norm(m)[0].numpy()          # (K, F) z-scored envelope per band
    lv = out[0].numpy()
    print(f"\ncase {i}: true={y[i]} rpm={rp}  v1_logits N/IR/B/OR = "
          f"{lv[0]:.2f}/{lv[1]:.2f}/{lv[2]:.2f}/{lv[3]:.2f}")
    for c in ['IR', 'B', 'OR']:
        row = []
        for mult, w in tpl[c]:
            best, bk, f0 = slotmax_z(zs, mult, rp)
            row.append(f"{mult:.3f}x({f0:.1f}Hz)={best:.2f}[b{bk}]")
        print(f"   {c:2s} max-over-bands slot z:  " + "  ".join(row))
    om = max(slotmax_z(zs, m_, rp)[0] for m_, _ in tpl['OR'])
    print(f"   -> OR presence (max over OR slots & bands) = {om:.3f}   vs  Normal logit TAU = {T.TAU}")
