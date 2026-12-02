"""iter2: iter1 (v1 + inner-race detector) made portable to any shaft speed / geometry.

Change w.r.t. iter1 (no change at all on the 1730-1797 rpm machine of the cases):
  * a template harmonic is only used if its whole tolerance window lies inside the envelope
    spectrum grid FGRID (5-600 Hz). The envelope is sampled at 1500 Hz and the grid stops at
    600 Hz, so a harmonic above 600 Hz (e.g. 2xBPFI = 10.83x above ~3290 rpm, 4xBSF above
    ~3780 rpm) or below 5 Hz (very slow shafts) is physically unobservable by this network.
    iter1/v1 crashed (empty bin index) in that case; now the harmonic is dropped and the
    remaining harmonic weights are renormalised. A class with no observable harmonic gets
    score 0 (no evidence), so it can never beat Normal = TAU.

iter1 description:

Everything is identical to v1 (filter bank, rectification, envelope at 1500 Hz, Fourier
projections, per-band z-score, B and OR templates, Normal logit = TAU) except:
  * a third template, IR, looks for BPFI and 2xBPFI in the envelope spectrum of every band;
  * the IR row of the head is now a real detector (weight 1 on the IR score, bias 0),
    exactly like the B and OR rows, instead of the constant -10.
All fault frequencies come from t2w_base.fault_orders(); nothing is fitted to data.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, BANDS, TAPS, POOL, FENV, WIN, FGRID, NPH, TAU)


def templates():
    """(class -> [(multiple of shaft speed, weight)]).

    B and OR are unchanged from v1 (their behaviour must be preserved).
    IR: an inner-race spall is struck by every ball that passes it, so the envelope shows
    BPFI and its harmonics. Fundamental weight 1.0, 2nd harmonic 0.5:
      - physically the impact train's fundamental carries most of the envelope energy, and
        the 2nd harmonic decays (pulse shape + load-zone amplitude modulation smear it);
      - 2xBPFI (10.83x) lies within one tolerance window of 3xBPFO (10.75x; the gap is
        0.076x = ~2.2 Hz at 29 Hz shaft, tolerance there is ~4 Hz). Giving it only half the
        weight caps what an outer-race fault can leak into the IR score at 1/3 of its 3xBPFO
        z-value, while the OR score (BPFO + 2xBPFO) collects the full fundamental.
    Shaft-rate sidebands (BPFI +/- 1x) are a classic IR signature but they depend on the
    load zone and can be absent (they are absent in the observed IR window); requiring them
    would dilute the score, so they are not part of the template.
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank (same as v1): channel 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y|  (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimate: envelope sampled at FS/POOL = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections at NPH phases, DC removed (same as v1)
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score of envelope spectrum
        # 5) bin selection: per (class, harmonic) S one-hot slots around f0.
        #    Tolerance 1 % of f0 (slip / speed uncertainty, rolling elements slide) + 1 Hz
        #    (grid resolution and the 1/0.5 s = 2 Hz spectral line width) -- same as v1.
        tpl = templates()
        order = ["IR", "B", "OR"]                # score index 0,1,2 -> logits 1,2,3
        slots, harm_w = [], []
        for c in order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                # observable only if the full +/-tol window is inside the envelope grid
                # (above FGRID[-1] the line is beyond the analysed envelope band; below
                # FGRID[0] it is indistinguishable from the removed DC / window leakage)
                if f0 - tol < FGRID[0] or f0 + tol > FGRID[-1]:
                    continue
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            hw = np.array(hw, dtype=float)
            # weighted mean of the observable harmonics' z-scores (renormalised); a class with
            # no observable harmonic gets an empty weight vector -> score 0 = "no evidence"
            harm_w.append(hw / hw.sum() if len(hw) else hw)
        if not slots:                                   # nothing observable at all:
            slots.append(np.array([0]))                 # one dummy slot with zero weight
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating a bin
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits. Normal = constant TAU (a fault must show a z > TAU = 3 peak pattern,
        #    i.e. a 3-sigma line in the envelope spectrum; same a-priori threshold as v1).
        #    IR, B, OR = their template scores with weight 1, bias 0 (symmetric treatment).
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
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3) = IR, B, OR
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
