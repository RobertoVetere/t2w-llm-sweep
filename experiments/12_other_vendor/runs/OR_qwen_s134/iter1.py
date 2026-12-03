"""iter1 -- v1 (t2w_base.HandNet) + a physically derived outer-race (OR) detector.

The only change with respect to v1 is that the OR branch is now a real detector:

  1) templates() gains the entry
         OR: (bpfo, 1.0), (2*bpfo, 0.5)
     Physics: the outer race is fixed to the frame, so a defect on it is struck by
     every ball at the constant rate BPFO = (N/2)(1 - r) * fr  (from
     t2w_base.fault_orders()).  The rectified envelope therefore shows pure tones
     at BPFO and its harmonics, and NO shaft sidebands: sidebands at +/-1*fr belong
     to the rotating inner race, which is exactly what separates an OR from an IR
     signature.  The first harmonic is the strongest and most reliable line
     (contact-impact harmonics decay in amplitude with order), so it carries weight
     1.0; the second harmonic only confirms and carries 0.5.
     3*bpfo is deliberately NOT used: at this geometry 3*bpfo = 10.75 shaft orders
     sits on top of 2*bpfi = 10.83 (inner-race family) and would excite both
     detectors; 2*bpfo = 7.17 shaft orders has no other characteristic order within
     its tolerance window, so the two OR lines stay clean.

  2) head: the OR logit is now the OR score (in v1 it was the constant -10).
     The Normal logit stays TAU = 3.0: a fault is declared only when its envelope
     z-score exceeds 3 in some band.  Healthy tonal/broadband spectra put z < ~1 on
     bearing-specific lines, while a contact fault puts z >= ~5 there, so 3 (v1's
     a-priori value) sits between the two regimes and preserves the no-false-alarm
     behaviour of v1.

Everything else (filter bank, rectification, decimation, Fourier phases, z-score,
bin slots, harmonic weights) is bit-identical to v1, so the IR and B detectors keep
exactly their v1 behaviour on faults of those types.
"""
import numpy as np
import torch, torch.nn as nn

# sampling / geometry constants and the bandpass formula come from the deployed
# module; fault frequencies are recomputed from the geometry inside templates().
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      bandpass, fault_orders)


def templates():
    """(class, [(shaft order, weight)]) -- orders chosen so they do not overlap
    between classes (module docstring)."""
    o = fault_orders()
    return {
        # inner race: BPFI + 3rd harmonic (2*bpfi ~= 3*bpfo, so the 2nd is skipped)
        # and the +/-1*fr sidebands of a rotating ring
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # ball: spin frequency and its 2nd/4th harmonics (2nd/4th chosen to stay
        # clear of bpfo/bpfi lines), fundamental only confirms
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # outer race: stationary ring -> BPFO and 2nd harmonic, no shaft sidebands
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0                        # shaft turning frequency (Hz)
        self.K = K
        # 1) bank of bandpass filters: channel 2k = +h_k, 2k+1 = -h_k
        #    h_k = normalised Hamming-windowed lowpass-difference (t2w_base.bandpass)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]         # torch conv1d is cross-correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum: ReLU(y) + ReLU(-y) = |y|  (rectification; weights are 1)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope sampled at FENV = FS/POOL = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) DFT of the Hann-windowed, mean-removed envelope, projected on NPH
        #    cosine phases; 1/hann.sum() keeps coefficients in amplitude units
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score per band
        # 5) bin selection: for every (class, harmonic) S one-hot slots around
        #    f0 = order*fr.  tol = 0.01*f0 + 1 Hz covers the Hann main lobe of the
        #    ~2 Hz resolution envelope spectrum (0.49 s window) plus a 1 % drift.
        tpl = templates()
        slots, harm_w = [], []
        for c in ["IR", "B", "OR"]:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean of the lines
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) class score = weighted mean of the harmonic z-scores
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 7) logits: Normal = TAU (see docstring); IR/B/OR logits = their scores
        #    (identity, weight 1); no negative bias on the OR logit anymore
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, H), (self.head, Wh)]:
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
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
