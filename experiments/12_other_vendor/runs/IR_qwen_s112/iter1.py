"""iter1 = v1 (t2w_base.HandNet) + an inner-race (IR) detector.

Change vs v1 (see REASONING_iter1.md for the argument):
  1. A new IR template [(bpfi, 1.0)] is added: the inner race rotates with
     the shaft, so every ball strikes the defect once per inner-race
     revolution; the impact rate is BPFI and the envelope spectrum carries a
     line at BPFI.
  2. The score vector gains an IR row and the head maps it onto the IR logit
     (in v1 the IR logit was the constant -10, which can never win).
  3. Everything else (filter bank, rectification, decimation, 8-phase
     Fourier, per-band z-score, B and OR templates, threshold TAU) is
     identical to v1, so the B and OR logits are unchanged for every input.

All fault frequencies are read from t2w_base.fault_orders() (change the
geometry there to re-target another bearing); nothing is fitted to data.
"""
import numpy as np
import torch, torch.nn as nn

from t2w_base import (WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      bandpass, fault_orders)


def templates():
    """(class, [(shaft multiple, weight)]) for the slot selector.

    B and OR are copied verbatim from t2w_base.templates() so that v1's
    behaviour on ball and outer-race faults is preserved (there are no
    B/OR examples in the current error report to fit against).
    IR (new): fundamental BPFI line only, weight 1.0. Physical argument:
    the 1st envelope line is the strongest and most robust signature of a
    race defect (one impact per pass); harmonic amplitudes decay with order
    as the impact transients damp, so a detector built on the 1st harmonic
    is the most sensitive to small faults and needs no dilution by weak
    2nd-harmonic bins.
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) bandpass filter bank: channel 2k = +h_k, 2k+1 = -h_k (as v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum -> |y|  (relu(y)+relu(-y) = |y|, the rectified band output)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope sampled at FENV = FS/POOL Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier in NPH phases with Hann window, DC-free:
        #    rows are hann*cos(2*pi*f*t - 2*pi*j/NPH); max over the 8 phases
        #    (after ReLU) approximates the amplitude at f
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
        # per-band z-score of the envelope spectrum (LayerNorm, no parameters)
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) slot selection: S one-hot slots per (class, harmonic); slot width
        #    tol = 1% of f0 (tolerates speed error) + 1 Hz (one grid cell)
        tpl = templates()
        order = ["IR", "B", "OR"]        # -> score rows 1, 2, 3
        slots, harm_w = [], []
        for c in order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((4, len(slots)))    # row 0 unused: Normal is a constant
        s = 0
        for c, hw in zip([1, 2, 3], harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 4, bias=False)
        # 6) logits: Normal = TAU (a-priori z-score threshold, as in v1);
        #    each fault class = its own score (identity map, weight 1.0)
        self.head = nn.Linear(4, 4)
        Wh = np.zeros((4, 4)); bh = np.zeros(4)
        bh[0] = TAU
        for c in (1, 2, 3):
            Wh[c, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):       # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                  # (B, K, L)
        z = torch.relu(self.fourier(e))               # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                             # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                             # (B, K, 4)
        sc = sc.max(dim=1).values                     # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
