"""iter1: v1 (HandNet) + outer-race detector. IR/B paths are kept identical to v1 (same weights, same slots).

Change: a 4th template "OR" = envelope line at BPFO (from t2w_base.fault_orders()), read in the same
z-scored envelope spectrum, same bands, same bin selection as IR/B. Its logit is the best-band z at BPFO
times a gain (see OR_GAIN)."""
import numpy as np
import torch, torch.nn as nn
import t2w_base as T
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU, bandpass, fault_orders, templates)

# Physical argument for a single-line OR template: an outer-race defect is fixed in the load zone, so each
# ball passage produces an impulse of nearly constant amplitude -> a clean line at BPFO. Its harmonics are
# weaker/band-dependent (inspection: 2xBPFO z~0.4 where BPFO z~3.3), so averaging them would dilute the evidence;
# we use the fundamental only.
OR_HARM = 1.0   # weight of BPFO line (single harmonic)
# IR/B scores average several harmonics and sidebands (more evidence -> threshold TAU=3 in z). The OR score is
# one line in ~3 bins (+-1% +1 Hz), so a lower z suffices: false-alarm chance of one z-scored bin exceeding 2 is
# a few %, and healthy windows were observed at <=0.5. Effective OR threshold z = 2.0 -> gain TAU/2.0.
OR_Z_THRESH = 2.0
OR_GAIN = TAU / OR_Z_THRESH


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        F = len(FGRID)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        tpl = templates()
        o = fault_orders()
        tpl["OR"] = [(o["bpfo"], OR_HARM)]
        names = ["IR", "B", "OR"]
        slots, harm_w = [], []
        for c in names:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                slots.append(np.where(np.abs(FGRID - f0) <= tol)[0])
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU                      # Normal: constant threshold
        Wh[1, 0] = 1.0; Wh[2, 1] = 1.0   # IR, B as in v1
        Wh[3, 2] = OR_GAIN               # OR: gain so that z=OR_Z_THRESH ties with Normal
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values
        return self.head(sc)
