"""iter1: v1 (t2w_base.HandNet) + an inner-race (IR) detector.

Why: v1's harmonic-template layer only had a template for class B, so the IR and OR
logits were constant 0 and could never beat the Normal logit (TAU = 3). An IR fault was
therefore structurally invisible. iter1 adds an IR template built from bearing physics;
the B path (filters, envelope, Fourier, z-score, B template, threshold) is unchanged, so
v1's behaviour on Normal and B is preserved exactly; OR is still not modelled (logit 0).
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID,
                      NPH, TAU)


def templates():
    """(class, [(multiple of shaft speed, weight)]). Lines chosen not to overlap
    between classes within the bin tolerance (1 % + 1 Hz) for the 6205 geometry."""
    o = fault_orders()
    return {
        # B: identical to v1 (2xBSF and 4xBSF dominate for a ball defect: it strikes
        # both races once per spin; BSF itself is weaker).
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # IR: a defect on the rotating inner race is struck at BPFI. It moves through
        # the load zone once per shaft revolution, so the impacts are amplitude-modulated
        # at 1x shaft -> sidebands at BPFI +/- 1x. Weights follow the expected line
        # amplitude relative to the carrier (matched-filter idea): BPFI = 1; 2xBPFI = 0.5
        # (short impacts give a slowly decaying comb, the 2nd line is a sizable fraction
        # of the 1st); each sideband = m/2 with load-zone modulation depth m ~ 0.5 -> 0.25.
        # Sidebands are supporting evidence, not a requirement: with a light radial load
        # (m -> 0) they vanish and the BPFI comb alone must still cross TAU.
        # 3xBPFO (10.75x) is avoided elsewhere; 2xBPFI (10.83x) is kept because OR is
        # not modelled here, so no cross-class overlap exists.
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5),
               (o["bpfi"] - 1.0, 0.25), (o["bpfi"] + 1.0, 0.25)],
    }


# class name -> row of the harmonic layer output (0 = IR, 1 = B, 2 = OR), head adds 1
CLASS_ROW = {"IR": 0, "B": 1, "OR": 2}


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank, channels 2k = +h_k, 2k+1 = -h_k (same as v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y|: full-wave rectification
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FS/POOL = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (same as v1)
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
        # 5) bin gathering: for each (class, harmonic) S one-hot slots covering
        #    |f - f0| <= 1 % f0 + 1 Hz (1 %: speed/slip uncertainty; 1 Hz: grid step)
        tpl = templates()
        order = ["IR", "B"]
        slots, harm_w, rows = [], [], []
        for c in order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean of harmonic z's
            rows.append(CLASS_ROW[c])
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        s = 0
        for r, hw in zip(rows, harm_w):
            H[r, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = constant TAU (a fault needs a mean harmonic z-score > 3,
        #    i.e. lines well above the envelope-spectrum noise floor), faults = scores.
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
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values             # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
