"""iter1: hand-written bearing diagnosis network (Text-to-Weights), v1 + IR and OR detectors.

v1 only had a detector for B (ball spin frequency); the IR and OR logits were the
constant 0, so an inner-race fault could never beat the Normal logit (TAU = 3).
That is exactly the field error. iter1 keeps v1's envelope-spectrum front end and
B detector unchanged and adds two detectors built the same way:
  IR: BPFI, 2xBPFI and the shaft-rate sidebands BPFI +- 1x
  OR: BPFO, 2xBPFO
All fault frequencies come from t2w_base.fault_orders().

Architecture (standard PyTorch layers only):
  Conv1d band-pass bank (+h/-h pairs) -> ReLU -> Conv1d 1x1 (|y|)
  -> AvgPool1d (envelope at 1500 Hz) -> Linear (Fourier, 8 phases) -> ReLU -> MaxPool (modulus)
  -> LayerNorm without parameters (z-score of envelope spectrum per band)
  -> Linear (bin gather around each fault line) -> MaxPool
  -> Linear (weighted sum of lines per class) -> max over bands -> logits
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU)

CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """(class, [(multiple of shaft speed, weight)]).

    Physics of each signature in the envelope spectrum:
    - IR: the defect is on the rotating inner ring, so it passes through the load
      zone once per revolution: impacts at BPFI amplitude-modulated at 1x shaft ->
      lines at BPFI and sidebands BPFI +- 1x. The BPFI line itself is the direct
      evidence (weight 1); 2xBPFI is the second harmonic of the impulse train
      (weight 0.5, impulses are short so harmonics are strong but secondary);
      each sideband carries roughly half the modulated energy of the carrier for
      a load-zone modulation depth near 1 (weight 0.25 each, two of them).
    - OR: the defect is fixed in the load zone, so impacts are not modulated:
      clean line at BPFO (weight 1) and its 2nd harmonic (weight 0.5, as for IR).
      3xBPFO is NOT used: 3*BPFO = 10.75 is within 0.7 % of 2*BPFI = 10.83, inside
      the +-1 % bin tolerance, so it would make IR and OR ambiguous. 2xBPFO=7.17 vs
      the nearest other line used (BPFI+1x = 6.42) is 10 % away.
    - B: unchanged from v1 (2xBSF and 4xBSF, since a ball defect hits both races
      per spin revolution, plus BSF at half weight).
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5),
               (o["bpfi"] - 1.0, 0.25), (o["bpfi"] + 1.0, 0.25)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)],
    }


FAULTS = ["IR", "B", "OR"]   # order of score channels = logits 1..3


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (as v1)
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
        # 3) low-pass + decimation -> envelope sampled at FENV = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections at NPH phases, DC removed (as v1)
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
        # 5) bin gather: for each (class, line) S one-hot slots.
        #    Tolerance 1 % of the line (slip / rpm uncertainty and bearing geometry
        #    tolerance) + 1 Hz (half the 2 Hz Hann main lobe of a 0.5 s window).
        tpl = templates()
        slots, harm_w = [], []
        for c in FAULTS:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                if len(idx) == 0:                # line outside the 5-600 Hz grid:
                    continue                     # it simply cannot contribute
                slots.append(idx)
                hw.append(wt)
            # weights normalised to sum 1 -> class score is a weighted mean z-score,
            # comparable to the same TAU for every class
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repetition
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((len(FAULTS), len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), len(FAULTS), bias=False)
        # 6) logits: Normal = constant TAU (z-score alarm level fixed a priori in v1,
        #    which has given zero false alarms in service); fault c = its score.
        self.head = nn.Linear(len(FAULTS), 4)
        Wh = np.zeros((4, len(FAULTS))); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(len(FAULTS)):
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
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
