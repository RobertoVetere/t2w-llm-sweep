"""Decisive probe: (1) sample-by-sample compare my numpy bandpass chain vs the net's torch
filters; (2) print the net's per-slot max-z values (what the gather actually selects);
(3) reproduce the v1 B logit exactly from those slot values. Separate analysis script."""
import numpy as np, torch
from t2w_base import HandNet, fault_orders, bandpass, FGRID, BANDS, WIN, TAPS, POOL

d = np.load("cases.npz")
X, y, rpm = d["X"], d["y"], d["rpm"]
o = fault_orders()
i = 0
net = HandNet(float(rpm[i]))
xb = torch.tensor(X[i][None, None], dtype=torch.float32)

with torch.no_grad():
    fb_out = net.fb(xb).numpy()          # (1, 2K, N)
    e_t = net.pool(net.absum(torch.relu(fb_out))).numpy()   # (1, K, L)

L = e_t.shape[2]
for k, (lo, hi) in enumerate(BANDS):
    h = bandpass(lo, hi)
    mine = np.abs(np.convolve(X[i], h[::-1], mode="valid"))[:L * POOL].reshape(L, POOL).mean(1)
    theirs = np.abs(fb_out[0, 2 * k])  # relu(hx)
    theirs2 = np.abs(fb_out[0, 2 * k + 1])  # relu(-hx)
    # net envelope = (relu(hx)+relu(-hx)) pooled
    net_env = np.abs(fb_out[0, 2 * k] + fb_out[0, 2 * k + 1])[:L * POOL].reshape(L, POOL).mean(1)
    d1 = np.abs(mine - net_env).max()
    # also compare raw (unrectified) correlation
    raw_mine = np.convolve(X[i], h[::-1], mode="valid")[:L * POOL]
    raw_net = (fb_out[0, 2 * k] - fb_out[0, 2 * k + 1])[:L * POOL]  # hx (zero where negative on one side)
    print(f"band {lo}-{hi}: |env diff| max = {d1:.6f}   env rms mine/net = {mine.std():.5f}/{net_env.std():.5f}")

# per-slot max-z from the actual forward
with torch.no_grad():
    yy = torch.relu(net.fb(xb))
    e = net.pool(net.absum(yy))
    z = torch.relu(net.fourier(e))
    m = z.view(net.K, 1, -1)
    m = torch.nn.functional.max_pool1d(m, 8, 8).view(net.K, net.F)
    zs = net.norm(m).numpy()   # (K, F)
fr = rpm[i] / 60.0
tpl = {"B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
       "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)]}
print("\nslot max-z per (class, harmonic) and per band (win 0):")
for c, hw in tpl.items():
    vals = []
    for mult, wt in hw:
        f0 = mult * fr
        tol = 0.01 * f0 + 1.0
        idx = np.where(np.abs(FGRID - f0) <= tol)[0]
        perband = zs[:, idx].max(axis=1)      # per-band max over slot bins
        print(f"  {c} {mult:.2f}x f0={f0:7.2f} tol={tol:4.2f} idx={FGRID[idx[0]]:.0f}..{FGRID[idx[-1]]:.0f} | per-band slotmax: {np.round(perband, 2)}")
    # replicate harm sum + max over bands
    s = 0
    tot = np.zeros(net.K)
    for mult, wt in hw:
        f0 = mult * fr
        idx = np.where(np.abs(FGRID - f0) <= 0.01 * f0 + 1.0)[0]
        tot += (wt / np.sum([w for _, w in hw])) * zs[:, idx].max(axis=1)
    print(f"  {c} score (max over bands) = {tot.max():.4f}")
print("v1 B logit for win 0:", end=" ")
with torch.no_grad():
    out = net(xb)
print(out.numpy()[0])
