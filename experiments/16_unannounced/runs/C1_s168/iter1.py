"""iter1: bearing diagnosis network written from physics (Text-to-Weights), no data fitting.

Changes with respect to v1 (t2w_base.HandNet):
  * v1 only had a ball (B) detector; IR and OR logits were constant 0, so an
    inner-race fault could never be reported. iter1 adds:
      - IR detector: carrier at BPFI confirmed by a shaft-rate sideband
        (BPFI - 1x or BPFI + 1x). Physics: the inner-race defect rotates with the
        shaft, so it passes through the load zone once per revolution and the
        impact train at BPFI is amplitude-modulated at the shaft frequency.
      - OR detector: carrier at BPFO confirmed by one of its harmonics
        (2xBPFO or 3xBPFO). Physics: the outer race is fixed, the defect stays
        in the load zone, so there is no shaft modulation; the impulse train is
        periodic and its envelope spectrum shows a harmonic series of BPFO.
  * The ball template, the front end (filter bank, envelope, envelope spectrum,
    z-score) and the Normal logit (constant TAU) are identical to v1, so the
    B score is numerically the same as in v1.

Architecture (standard PyTorch layers only):
  Conv1d band-pass bank (+h/-h) -> ReLU -> Conv1d 1x1 (|y|) -> AvgPool (envelope at 1500 Hz)
  -> Linear (Fourier, 8 phases) -> ReLU -> MaxPool (modulus) -> LayerNorm (z-score)
  -> Linear (gather bins around each line) -> MaxPool (best bin within speed tolerance)
  -> Linear (gather alternatives of each evidence group) -> MaxPool (best alternative)
  -> Linear (weighted mean of evidence groups per class) -> max over bands
  -> Linear head: logits [Normal, IR, B, OR]
"""
import numpy as np
import torch
import torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH,
                      CLASSES)

# Detection threshold on the template score (z-score units). Same value as v1:
# in a z-scored envelope spectrum of ~600 bins with Gaussian-like noise, z > 3
# happens by chance in ~0.1 % of bins; a score that is a weighted MEAN of two or
# more independent lines exceeding 3 is far rarer, so the false-alarm rate does
# not increase by adding detectors.
TAU = 3.0

# Speed / slip tolerance of every line: 1 % of its frequency (rolling elements
# slip 1-2 % with respect to pure kinematics, and the nominal rpm is uncertain by
# a similar amount) plus 1 Hz (the resolution of the 1 Hz FGRID / 0.5 s window,
# whose Rayleigh resolution is 2 Hz, i.e. +-1 Hz).
REL_TOL = 0.01
ABS_TOL = 1.0

SHAFT = 1.0  # shaft order (1x) - kinematic, not a bearing-geometry frequency


def templates():
    """Per class: list of evidence groups (weight, [alternative orders]).

    A group's value is the best z among its alternatives; the class score is the
    weighted mean of its groups. All fault orders come from fault_orders().
    """
    o = fault_orders()
    return {
        # Ball: unchanged from v1. A ball spin defect strikes both races once per
        # spin revolution -> envelope lines at 2xBSF (dominant) and 4xBSF, with
        # the fundamental BSF weaker (half weight).
        "B": [(1.0, [2 * o["bsf"]]),
              (1.0, [4 * o["bsf"]]),
              (0.5, [o["bsf"]])],
        # Inner race: carrier BPFI plus ONE shaft-rate sideband. Equal weights:
        # the AM model a(t)*p(t) puts comparable energy in carrier and first
        # sidebands when modulation is deep (defect passes in and out of the
        # load zone). Only the stronger sideband is required because the phase
        # between the load-zone modulation and the impact train often makes the
        # sidebands asymmetric. Requiring two lines spaced exactly 1x apart
        # around BPFI makes the template specific (a single random peak cannot
        # reach TAU on its own: it would need z >= 6).
        "IR": [(1.0, [o["bpfi"]]),
               (1.0, [o["bpfi"] - SHAFT, o["bpfi"] + SHAFT])],
        # Outer race: carrier BPFO plus ONE of its harmonics (the impulse train
        # is periodic at BPFO, so its envelope has a harmonic series; which
        # harmonic is strongest depends on the impulse shape, hence the max).
        # No shaft sidebands are used: the fixed defect is not modulated by 1x.
        "OR": [(1.0, [o["bpfo"]]),
               (1.0, [2 * o["bpfo"], 3 * o["bpfo"]])],
    }


SCORE_CLASSES = ["IR", "B", "OR"]   # score index c -> logit index c+1 (CLASSES order)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (same as v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y| (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope sampled at FENV = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections at NPH phases, Hann window, DC removed (same as v1)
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

        # 5) line slots: one slot per distinct order, S one-hot rows per slot
        tpl = templates()
        orders = []                                   # distinct line orders
        def slot_of(mult):
            for s, m in enumerate(orders):
                if abs(m - mult) < 1e-9:
                    return s
            orders.append(mult)
            return len(orders) - 1
        groups = []                                   # (class idx, weight, [slot ids])
        for c, name in enumerate(SCORE_CLASSES):
            for wt, alts in tpl[name]:
                groups.append((c, wt, [slot_of(m) for m in alts]))
        slots = []
        for mult in orders:
            f0 = mult * fr
            tol = REL_TOL * f0 + ABS_TOL
            idx = np.where(np.abs(FGRID - f0) <= tol)[0]
            slots.append(idx)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)

        # 6) evidence groups: best of the alternatives of each group
        A = max(len(g[2]) for g in groups)
        self.A, self.ng = A, len(groups)
        Ga = np.zeros((len(groups) * A, len(slots)))
        for gi, (_, _, alts) in enumerate(groups):
            for q in range(A):
                Ga[gi * A + q, alts[min(q, len(alts) - 1)]] = 1.0  # pad by repeating
        self.altgather = nn.Linear(len(slots), len(groups) * A, bias=False)
        self.altmax = nn.MaxPool1d(A, A)

        # 7) class score = weighted mean of its groups (weights normalised per class)
        H = np.zeros((3, len(groups)))
        for gi, (c, wt, _) in enumerate(groups):
            H[c, gi] = wt
        H /= H.sum(axis=1, keepdims=True)
        self.harm = nn.Linear(len(groups), 3, bias=False)

        # 8) logits: Normal = constant TAU; fault c = its score. A fault wins only
        # when its evidence exceeds TAU and the other fault scores.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.altgather, Ga), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L) envelopes
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        v = self.altmax(self.altgather(g).view(B * K, 1, -1)).view(B, K, self.ng)
        sc = self.harm(v)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
