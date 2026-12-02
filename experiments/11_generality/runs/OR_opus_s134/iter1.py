"""iter1: v1 (t2w_base.HandNet) + an outer-race (OR) detector.

Same front end as v1 (band-pass bank -> rectification -> envelope at 1500 Hz -> envelope
spectrum -> per-band z-score). The only change is a third template, OR, built from BPFO
harmonics, and the OR logit now reads that template's score instead of a constant -10.
IR and B templates, slots, weights and the Normal threshold TAU are exactly those of v1, so
v1's behaviour on IR and B windows is unchanged except where the new OR score is larger.
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (fault_orders, templates, bandpass, BANDS, TAPS, POOL, FENV, WIN,
                      FGRID, NPH, TAU)


def or_template():
    """OR: harmonics of BPFO, with physically argued weights.

    An outer-race defect is fixed in space (in the load zone), so every ball that rolls over it
    produces an impact of the same strength: the envelope is a periodic impulse train at BPFO
    with NO amplitude modulation, hence no shaft/cage sidebands (unlike IR, whose defect rotates
    through the load zone). Its envelope spectrum is a comb n*BPFO whose amplitude decays with n
    (finite impulse width + the 0.5 s Hann window), so the fundamental is the most reliable line.
      - 1xBPFO, weight 1.0: the dominant, best-resolved line.
      - 2xBPFO, weight 0.5: confirms the comb, but halved because it sits only 0.1 shaft orders
        from 3xBSF (ball faults) for the default 6205 geometry, i.e. inside the Hann main lobe
        of a 0.5 s window, so it cannot be cleanly separated from a ball-fault line.
      - 3xBPFO is NOT used: it lies 0.075 orders from 2xBPFI, the strongest second line of an
        inner-race fault, and would make IR faults vote for OR.
    """
    o = fault_orders()
    return [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)]


def competing_orders():
    """Lines produced by the OTHER fault types (shaft orders), used to keep OR slots away from them:
    BPFI harmonics and their 1x/2x shaft sidebands (IR is modulated by shaft rotation), and BSF
    harmonics (ball faults)."""
    o = fault_orders()
    lines = []
    for n in range(1, 5):
        lines.append(n * o["bpfi"])
        lines.append(n * o["bsf"])
        for k in (1, 2):
            lines += [n * o["bpfi"] - k, n * o["bpfi"] + k]
    return np.array(lines)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass bank (identical to v1): channel 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) ReLU(+h) + ReLU(-h) = |y|  (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FENV = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (identical to v1)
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

        # 5) bin selection. IR and B: exactly v1 (tolerance 1 % speed uncertainty + 1 Hz grid step).
        tpl = dict(templates())
        tpl["OR"] = or_template()
        comp_hz = competing_orders() * fr
        slots, harm_w = [], []
        for c in ["IR", "B", "OR"]:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0            # v1: 1 % slip/speed error + 1 Hz grid step
                if c == "OR":
                    # Guard: an OR slot may not reach more than half-way to the nearest line of
                    # another fault type (otherwise it would claim that line), but never below
                    # one grid step (1 Hz), the resolution of FGRID.
                    gap = np.min(np.abs(comp_hz - f0))
                    tol = min(tol, max(1.0, 0.5 * gap))
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                if len(idx) == 0:                 # f0 outside the grid: nearest bin
                    idx = np.array([int(np.argmin(np.abs(FGRID - f0)))])
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean of harmonic z-scores
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition (max unaffected)
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = constant TAU (z = 3, a 3-sigma line is a fault, as in v1);
        #    IR, B, OR = their template scores with unit gain, so all three faults are compared on
        #    the same z-score scale and the same 3-sigma threshold.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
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
        e = self.pool(self.absum(y))                    # (B, K, L) envelope per band
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-scored envelope spectrum per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)  IR, B, OR
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
