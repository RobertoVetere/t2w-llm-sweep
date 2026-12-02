"""iter1: v1 (t2w_base.HandNet) + an outer-race (OR) detector written from bearing physics.

Same pipeline as v1 (band-pass bank -> |.| -> envelope -> Fourier modulus -> per-band z-score
-> bin gather around fault frequencies -> harmonic weighting -> max over bands), with a third
template, OR, added. The IR and B templates, the Normal constant TAU and their head weights are
identical to v1, so IR/B/Normal decisions only change when the OR score is the largest one.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, templates, bandpass, FS, WIN, TAPS, POOL, FENV,
                      BANDS, FGRID, NPH, TAU)


def or_template():
    """OR harmonics (multiple of shaft speed, weight).

    An outer-race defect is fixed in the load zone, so every ball pass gives an impact of
    roughly the same strength: the envelope spectrum is a clean comb at k*BPFO with no
    shaft-rate sidebands (unlike IR, which rotates through the load zone).
    Harmonic choice (checked against the other templates via fault_orders(), so it stays valid
    for any geometry with similar ratios):
      * BPFO, weight 1.0: the fundamental is the strongest line of the comb.
      * 2xBPFO, weight 0.5: second harmonic, but it lies close to 3xBSF (7.17 vs 7.07 orders for
        a 6205), which a ball fault can excite; half weight bounds that crosstalk to 1/3 of the
        3xBSF z-score.
      * 3xBPFO is NOT used: it nearly coincides with 2xBPFI (10.75 vs 10.83 orders), so an IR
        fault would light it.
    """
    o = fault_orders()
    return [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)]


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: +h_k / -h_k pairs (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation to the envelope rate FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections at NPH phases, DC removed (identical to v1)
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
        # 5) bin gather: v1 IR and B templates unchanged + new OR template
        tpl = dict(templates())
        tpl["OR"] = or_template()
        classes = ["IR", "B", "OR"]
        slots, harm_w = [], []
        for c in classes:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                # same tolerance as v1: 1 % slip/speed uncertainty + 1 Hz grid/leakage
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean of harmonic z-scores
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        nc = len(classes)
        H = np.zeros((nc, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), nc, bias=False)
        # 6) head: Normal = constant TAU (z=3, a priori false-alarm threshold, same as v1);
        #    each fault logit = its template score with unit weight, so OR competes with IR/B
        #    and Normal on exactly the same scale (no OR-specific threshold needed).
        self.head = nn.Linear(nc, 4)
        Wh = np.zeros((4, nc)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(nc):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band per class
        out = self.head(sc)
        return (out, sc) if return_scores else out
