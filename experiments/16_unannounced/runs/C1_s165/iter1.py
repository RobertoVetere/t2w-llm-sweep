"""iter1: hand-written bearing diagnosis network (Text-to-Weights), successor of v1.

Same pipeline as v1 (t2w_base.HandNet): band-pass bank -> rectification -> envelope at
1500 Hz -> envelope spectrum by Fourier projections -> per-band z-score -> bins around
each fault line -> weighted sum of harmonics -> max over bands -> logits.

Change from v1: v1 only had a template for B (ball); the IR and OR logits were the
constant 0, so an inner-race fault could never be reported. iter1 adds physics-based
templates for IR (BPFI and 2xBPFI) and OR (BPFO and 2xBPFO). The B template and every
other weight is identical to v1. All fault orders come from t2w_base.fault_orders().
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU, CLASSES,
                      fault_orders, bandpass)


def line_tol(f0):
    # Half-width of the search window around a fault line (Hz): 1 % for slip and speed
    # uncertainty (rolling elements skid a little, rpm is nominal) + 1 Hz for the
    # 1 Hz grid / 2 Hz main-lobe of the Hann-windowed 0.5 s envelope spectrum. Same as v1.
    return 0.01 * f0 + 1.0


def templates():
    """{class: [(order in shaft multiples, harmonic number, weight)]}.

    Physics:
    - IR: a spall on the inner race is struck once per ball pass -> impacts at BPFI.
      Impacts are short, so the envelope also carries 2xBPFI; it is weaker, weight 0.5.
    - B: v1 template, unchanged (a ball spall hits both races once per spin -> 2xBSF is
      the dominant line, 4xBSF next, BSF itself is weaker).
    - OR: stationary spall in the load zone -> very regular impacts at BPFO with strong
      harmonics; 2xBPFO is about as strong as BPFO, so both weight 1.0.
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1, 1.0), (2 * o["bpfi"], 2, 0.5)],
        "B":  [(2 * o["bsf"], 2, 1.0), (4 * o["bsf"], 4, 1.0), (o["bsf"], 1, 0.5)],
        "OR": [(o["bpfo"], 1, 1.0), (2 * o["bpfo"], 2, 1.0)],
    }


def usable_lines(fr):
    """Turn templates into lines in Hz, dropping ambiguous harmonics.

    A harmonic (n >= 2) is dropped when, at this speed and geometry,
      (a) it falls outside the envelope-spectrum grid, or
      (b) its search window overlaps the window of a line of another class (it would
          give evidence to two classes at once, e.g. 2xBPFI vs 3xBPFO), or
      (c) it overlaps an integer shaft harmonic: unbalance, misalignment and looseness
          put k x shaft lines in the envelope of healthy machines, so they are not
          evidence of a bearing fault.
    The fundamental of each class (n = 1, or the strongest line of B) is always kept,
    so each class keeps at least one line. With the current geometry nothing is dropped
    and the B lines are exactly those of v1.
    """
    tpl = templates()
    all_lines = [(c, m * fr) for c, lst in tpl.items() for m, _, _ in lst]
    out = {}
    for c, lst in tpl.items():
        keep = []
        for i, (m, n, wt) in enumerate(lst):
            f0 = m * fr
            essential = (i == 0)              # first entry = class's main line
            bad = f0 + line_tol(f0) > FGRID[-1] or f0 - line_tol(f0) < FGRID[0]
            for c2, f2 in all_lines:
                if c2 != c and abs(f0 - f2) <= line_tol(f0) + line_tol(f2):
                    bad = True
            k = round(f0 / fr)
            if n >= 2 and k >= 1 and abs(f0 - k * fr) <= line_tol(f0):
                bad = True
            if essential or not bad:
                keep.append((f0, wt))
        out[c] = keep
    return out


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank (same as v1): channel 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+h) + relu(-h) = |y| (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (as v1)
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
        # 5) bin selection: for each (class, line) S one-hot slots around the line
        lines = usable_lines(fr)
        order = ["IR", "B", "OR"]               # score index c -> logit c+1
        slots, harm_w = [], []
        for c in order:
            hw = []
            for f0, wt in lines[c]:
                idx = np.where(np.abs(FGRID - f0) <= line_tol(f0))[0]
                slots.append(idx)
                hw.append(wt)
            # weights normalised to sum 1: class score = weighted mean z of its lines,
            # so it is on the same z scale as the Normal threshold TAU.
            harm_w.append(np.array(hw) / np.sum(hw))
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
        # 6) logits: Normal = constant TAU (z = 3: a line 3 standard deviations above
        #    the envelope-spectrum background, fixed a priori as in v1); fault c = score.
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
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
