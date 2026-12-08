"""iter1: hand-written bearing-fault network (Text-to-Weights), revision of v1.

Change versus v1: v1 only had a template for B (ball); its IR and OR logits were
the constant 0, so an inner-race fault could never be reported. iter1 adds
physics templates for IR (BPFI) and OR (BPFO) and keeps B and Normal exactly
as in v1. Architecture is unchanged (standard PyTorch layers only):

  Conv1d band-pass bank (+h/-h pairs) -> ReLU -> Conv1d 1x1 (|y|, rectification)
  -> AvgPool1d (low-pass + decimation: envelope at 1500 Hz)
  -> Linear (Fourier at 8 phases) -> ReLU -> MaxPool (modulus)
  -> LayerNorm without parameters (z-score of the envelope spectrum per band)
  -> Linear (bin selection around each fault frequency) -> MaxPool
  -> Linear (weighted sum of harmonics per class) -> max over bands
  -> logits [Normal, IR, B, OR]

All fault frequencies come from t2w_base.fault_orders() (bearing geometry).
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      CLASSES, fault_orders, bandpass)


def templates():
    """class -> [(multiple of shaft speed, weight)].

    Weights: the fundamental of the defect frequency gets 1.0; its harmonics get
    a lower weight because the impact train's envelope spectrum decays with the
    harmonic number (finite impulse width + 1% speed slip smearing higher orders).

    - IR: a defect on the rotating inner race is struck by the balls at BPFI.
      Fundamental BPFI (1.0) and 2xBPFI (0.5). BPFI+-1x sidebands (load-zone
      modulation) are NOT used: their size depends on load direction and they
      would dilute the average; the 1x line itself is also produced by
      unbalance/looseness, so it is not fault-specific.
    - OR: a defect on the stationary outer race is struck at BPFO with no
      modulation. Fundamental BPFO (1.0) and 2xBPFO (0.5). 3xBPFO is NOT used:
      for this geometry 3*BPFO and 2*BPFI are only 0.6 orders apart (inside the
      +-(1%+1 Hz) tolerance), so it would not discriminate IR from OR.
    - B: unchanged from v1 (ball spin: the defect hits both races once per spin
      revolution, so 2xBSF dominates; BSF itself at half weight).
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)],
    }


FAULTS = ["IR", "B", "OR"]          # order of fault logits after Normal


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass filter bank: channel 2k = +h_k, 2k+1 = -h_k (same as v1;
        #    bands cover the structural resonances excited by the impacts)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y|  (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass and decimation -> envelope sampled at FENV = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier at NPH phases with a Hann window, DC removed; the max over
        #    phases of relu(projection) approximates the modulus (error < 1-cos(pi/8))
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
        # z-score of each band's envelope spectrum: a fault line is judged by how
        # many standard deviations it stands above that band's own spectrum, so
        # the score is independent of gain, sensor and machine loudness.
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) bin selection: for each (class, harmonic) S one-hot slots.
        #    Tolerance +-(1% of f0 + 1 Hz): 1% covers speed uncertainty/slip
        #    of the rolling elements, 1 Hz is the grid step (same as v1).
        tpl = templates()
        slots, harm_w = [], []
        for c in FAULTS:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                if len(idx) == 0:                 # line outside the grid: use
                    idx = np.array([int(np.argmin(np.abs(FGRID - f0)))])  # nearest bin
                    wt = 0.0                      # but give it no weight
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / max(np.sum(hw), 1e-12))  # weighted mean of z
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)       # strongest bin inside the tolerance
        nF = len(FAULTS)
        H = np.zeros((nF, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), nF, bias=False)
        # 6) logits: Normal = constant TAU = 3 (a line 3 sigma above its band's
        #    envelope spectrum is unlikely by chance: same a-priori threshold as
        #    v1, shared by all fault classes so they compete on equal terms);
        #    each fault logit = its weighted mean z-score.
        self.head = nn.Linear(nF, 4)
        Wh = np.zeros((4, nF)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(nF):
            Wh[CLASSES.index(FAULTS[c]), c] = 1.0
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
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
