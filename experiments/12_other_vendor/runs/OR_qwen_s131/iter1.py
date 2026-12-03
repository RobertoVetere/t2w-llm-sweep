"""Iter1: v1 (t2w_base.HandNet) + a physically-derived outer-race (OR) detector.

Only change versus v1
---------------------
* The OR template is restored in the slot-selection stage:
      OR:  BPFO (w=1.0), 2*BPFO (w=1.0), 3*BPFO (w=0.5)
  Physical argument (stated next to the weights below): a crack on the outer
  race is fixed in the housing frame, so each rolling element strikes it once
  per ball revolution and the vibration envelope is an (approx.) impulse
  train at the ball-pass-frequency-outer BPFO with decaying harmonics.
  Unlike an inner-race or ball fault, the defect does NOT rotate with the
  shaft, so no shaft-sideband structure is required around BPFO (observed
  in the failure case: BPFO+/-1x-shaft sidebands are weak, z < 2.3, i.e.
  below the alarm threshold).
* The head routes the OR score to the 4th logit (v1 emitted the constant
  -10 there).  Normal logit stays the a-priori threshold TAU = 3.0.

Everything else (filter bank, rectification, decimation, Fourier modules,
per-band z-score, slot tolerance, harmonics weights for IR and B, TAU) is
identical to v1, therefore v1's behaviour on Normal / IR / B is preserved.
All weights come from formulas / physical arguments; nothing is fitted.
All fault frequencies come from t2w_base.fault_orders() so that a change of
bearing geometry or shaft speed is picked up automatically.
"""
import math
import numpy as np
import torch, torch.nn as nn

from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      bandpass, fault_orders)


def templates():
    """(fault class, [(shaft-order multiple, weight)]) for the slot selector.

    Weights follow the expected relative strength of the envelope lines:
    the fundamental and its first strong harmonic weigh 1.0, weaker lines
    0.5 (impact harmonics decay with order; sideband lines, which exist
    only for rotating defects, weigh 0.5).
    """
    o = fault_orders()                       # orders from t2w_base geometry
    return {
        # inner race: defect rotates with the shaft -> BPFI + shaft sidebands
        # (kept exactly as v1)
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0),
               (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # ball: spin of the element -> BSF and its harmonics (kept as v1)
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # outer race (NEW in iter1): stationary defect -> BPFO impulse train;
        # harmonics 2x and 3x BPFO are present but weaker (decay of impact
        # harmonics), hence weights 1.0, 1.0, 0.5.  No sidebands: the defect
        # is fixed to the housing, not modulated by shaft speed.
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 0.5)],
    }


class Net(torch.nn.Module):
    """Hand-written envelope detector.  Same architecture as v1's HandNet,
    plus the OR slot group and the OR logit wired to the OR score."""

    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0                      # shaft frequency in Hz
        self.K = K
        # 1) bank of pass-band filters: channel 2k = +h_k, 2k+1 = -h_k.
        #    h_k = windowed-sinc difference (anti-aliased LP pair),
        #    Hamming window (low ripple in the stop band), power-normalised
        #    so every band has unit gain at the centre of the pass band.
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]       # conv1d of torch is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) sum of the +/- pairs -> |y| (full-wave rectification = envelope)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0   # pair sum = |y|
        # 3) low-pass + decimation: envelope sampled at FS/POOL = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projection on NPH phases with a Hann window,
        #    DC removed (Hann keeps the leakage of each 1 Hz bin local).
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
        # per-band z-score (no learnable parameters): a fault line is
        # abnormal relative to the rest of its band
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) slot selection: for each (class, harmonic) S one-hot slots;
        #    a slot covers every 1 Hz grid bin within 1 % of the target
        #    frequency (plus 1 Hz) -> robust to small rpm/geometry errors.
        tpl = templates()
        slots, harm_w = [], []
        for c in ['IR', 'B', 'OR']:          # iter1: OR group added
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr               # Hz at the running speed
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # normalised weights
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeat
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)     # strongest bin inside the slot
        # 6) per-class score = weighted sum of its harmonic slots
        #    (weights from templates(): 1.0 fundamentals, 0.5 weak lines)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in zip(range(3), harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 7) logits: Normal = a-priori threshold TAU (z-score at which a
        #    single band line is declared an anomaly, fixed at 3.0 as in v1);
        #    fault logits = their scores.  iter1: OR logit is the OR score
        #    instead of v1's constant -10 (no detector).
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU                           # normal = threshold constant
        for c in range(3):                    # identity routing N<0, IR, B, OR
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)           # hand-written weights: frozen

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
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band per class
        out = self.head(sc)
        return (out, sc) if return_scores else out
