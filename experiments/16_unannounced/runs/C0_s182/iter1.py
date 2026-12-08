"""iter1: hand-written bearing diagnosis network (Text-to-Weights), no data fitting.

Change with respect to v1 (t2w_base.HandNet):
  v1 only had a template for the ball fault (B). The IR and OR score rows of its
  harmonic layer were all zeros, so the IR and OR logits were constant 0 and the
  network could never output IR or OR, whatever the vibration. That is exactly the
  field error (inner-race fault called Normal). iter1 adds physically derived
  templates for IR and OR; the front end (filter bank, envelope, envelope spectrum,
  z-score), the B template and the Normal threshold are unchanged, so v1's
  behaviour on healthy windows and on ball faults is preserved.

Architecture (standard PyTorch layers only):
  Conv1d band-pass bank (+h/-h pairs) -> ReLU -> Conv1d 1x1 (|y|, rectification)
  -> AvgPool1d (low-pass + decimation: envelope at 1500 Hz)
  -> Linear (Fourier projections, 8 phases) -> ReLU -> MaxPool (modulus)
  -> LayerNorm without parameters (z-score of the envelope spectrum per band)
  -> Linear (bin selection around each fault frequency) -> MaxPool (frequency tolerance)
  -> Linear (weighted sum of harmonics / sidebands per class) -> max over bands
  -> logits [Normal, IR, B, OR]
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU)

CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """class -> [(multiple of shaft speed, weight)].

    All orders come from fault_orders() (bearing geometry), never hard-coded.
    Weights are physical priors on where the envelope energy of each fault lives;
    each template is normalised to sum 1, so the class score is a weighted mean of
    z-scores and is directly comparable with the a-priori threshold TAU.
    Harmonics were chosen so that no slot of one class falls inside the tolerance
    window (1 % + 1 Hz) of a slot of another class (checked for 6205 geometry:
    the closest pair is 2xBSF=4.71 vs BPFI-1x=4.42, i.e. ~8 Hz apart at 1730 rpm,
    wider than both tolerances added).
    """
    o = fault_orders()
    return {
        # IR: the defect rotates with the shaft, so it passes through the load zone
        # once per revolution: the impact train at BPFI is amplitude-modulated at
        # 1x, giving sidebands BPFI +/- 1x. The fundamental carries most energy
        # (weight 1); 2xBPFI is usually weaker (0.5); each sideband 0.25.
        # 3xBPFO (10.76x) sits ~2 Hz from 2xBPFI (10.83x), but OR does not use
        # 3xBPFO, so the IR slot stays unambiguous.
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5),
               (o["bpfi"] - 1.0, 0.25), (o["bpfi"] + 1.0, 0.25)],
        # B: identical to v1 (ball spin: energy at 2xBSF since a ball defect hits
        # both races per spin; fundamental weaker). Kept unchanged on purpose.
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # OR: the outer race is stationary, the defect sits at a fixed position in
        # the load zone, so impacts are strong and unmodulated: clear BPFO line
        # plus harmonics. 3xBPFO is skipped (collides with 2xBPFI, see above);
        # 4xBPFO = 14.34x is free.
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (4 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (windowed-sinc band-pass,
        #    unit energy, bands cover the structural resonances excited by impacts)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y| (rectification, weight 1 by identity)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation (envelope at FS/POOL = 1500 Hz > 2x600 Hz grid)
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier at NPH phases with Hann window, DC removed; max over phases of
        #    relu(projection) approximates the modulus (error <= 1-cos(pi/NPH) = 7.6 %)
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
        # z-score of the envelope spectrum per band: makes the score independent of
        # signal level, so it transfers to other machines/sensors
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) bin selection: for each (class, harmonic), S one-hot slots covering
        #    +/- (1 % + 1 Hz): 1 % covers speed uncertainty and ball slip, 1 Hz
        #    is the 1/0.5 s spectral resolution of the 0.5 s window
        tpl = templates()
        order = ["IR", "B", "OR"]                 # score index c -> logit c+1
        slots, harm_w = [], []
        for c in order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weights sum to 1 per class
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
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = constant TAU (a fault must reach a weighted mean
        #    z-score of 3, i.e. a 3-sigma line pattern, to beat Normal); fault
        #    logits = their scores. Same threshold as v1, which never raised a false
        #    alarm, and the same threshold for all three fault classes.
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
        e = self.pool(self.absum(y))                    # (B, K, L) envelope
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
