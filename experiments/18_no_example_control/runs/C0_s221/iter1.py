"""Iteration 1 of the hand-written bearing network (Text-to-Weights).

Same signal chain as v1 (t2w_base.HandNet): band-pass bank -> rectification ->
low-pass/decimation (envelope at 1500 Hz) -> Fourier magnitude on a 1 Hz grid ->
z-score of the envelope spectrum per band -> pick bins at fault lines ->
weighted harmonic sum -> max over bands -> logits [Normal, IR, B, OR].

Changes (see REASONING_iter1.md):
  1. The envelope of every band is divided by its own mean (dimensionless
     modulation spectrum) and the z-score uses a tiny epsilon. In v1 the
     LayerNorm epsilon (1e-5) was 10 to 10^4 times larger than the variance of
     the envelope spectrum, so all z-scores were crushed (x0.3 in 1-3 kHz,
     x0.01 in 10-22 kHz) and weak faults (ball faults) could never reach TAU.
  2. TAU is now the extreme-value level of a pure-noise z-scored spectrum
     (Rayleigh magnitudes over all bands x bins), from a formula.
  3. Ball class: two physical hypotheses instead of one averaged template,
     and a wider tolerance for ball-spin slip.
IR and OR templates, filters and envelope are unchanged.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH

CLASSES = ["Normal", "IR", "B", "OR"]

# Decision threshold on the z-score of the envelope spectrum.
# Under the healthy hypothesis the envelope-spectrum magnitudes at bins with no
# periodic component are Rayleigh distributed (magnitude of a complex Gaussian):
# mean = s*sqrt(pi/2), std = s*sqrt(2 - pi/2). The largest of N such bins is about
# s*sqrt(2 ln N). We require the fault evidence to exceed the largest noise bin
# expected over the whole search space (all bands x all grid bins), so a healthy
# machine has ~one chance in N of any noise line reaching TAU even before the
# template averaging (which lowers noise further).
_N_SEARCH = len(BANDS) * len(FGRID)
TAU = (math.sqrt(2 * math.log(_N_SEARCH)) - math.sqrt(math.pi / 2)) / math.sqrt(2 - math.pi / 2)  # ~4.19

# Frequency tolerance of a fault line: 1 % of the line (speed estimate and
# contact-angle uncertainty, as in v1) + 1 Hz (half the 2 Hz resolution of a 0.5 s window).
TOL_REL = 0.01
TOL_ABS = 1.0
# Ball lines: the ball does not roll purely (spin slip), so BSF lines wander more
# than race lines; the usual bound quoted for rolling-element slip is 1-2 %. Use 2 %.
TOL_REL_BALL = 0.02

# Floors that only protect against division by zero on a dead channel; they are
# many orders of magnitude below any real envelope mean (~1e-3 g) or dimensionless
# spectrum variance (~1e-6).
ENV_FLOOR = 1e-12
LN_EPS = 1e-14


def templates():
    """(class/hypothesis, [(multiple of shaft speed, weight)], relative tolerance).

    IR and OR exactly as in v1. Ball: a defect on a ball hits the races once per
    ball-spin revolution per race. If it strikes both races (most common, the defect
    passes through both contacts) the impact rate is 2xBSF and its harmonic 4xBSF;
    if it only strikes one race (defect near the spin axis edge, or loaded on one
    side) the rate is BSF with harmonic 2xBSF. Which case occurs depends on the
    defect position, so the two are separate hypotheses combined with a max, not
    averaged together (averaging lets a missing line dilute a real one).
    3xBSF (~7.07x) and BSF-FTF (~1.96x) are avoided: they fall within the
    tolerance of shaft harmonics 7x and 2x for this geometry family.
    """
    o = fault_orders()
    return [
        ("IR", [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)], TOL_REL),
        ("B", [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0)], TOL_REL_BALL),   # both races struck
        ("B", [(o["bsf"], 1.0), (2 * o["bsf"], 1.0)], TOL_REL_BALL),       # one race struck
        ("OR", [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)], TOL_REL),
    ]


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (ReLU of both = |y|)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # torch conv1d is a correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) sum of pairs -> |y| (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections at NPH phases, Hann window, DC removed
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
        # z-score with an epsilon that is negligible against the real spectrum variance
        self.norm = nn.LayerNorm(F, eps=LN_EPS, elementwise_affine=False)
        # 5) bin selection: S one-hot slots per (hypothesis, line)
        tpl = templates()
        slots, rows = [], []
        for name, lines, tol_rel in tpl:
            r = []
            for mult, wt in lines:
                f0 = mult * fr
                tol = tol_rel * f0 + TOL_ABS
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                r.append((len(slots), wt))
                slots.append(idx)
            rows.append((name, r))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # weighted mean of the lines of each hypothesis (weights sum to 1)
        H = np.zeros((len(rows), len(slots)))
        for h, (name, r) in enumerate(rows):
            tot = sum(wt for _, wt in r)
            for s, wt in r:
                H[h, s] = wt / tot
        self.harm = nn.Linear(len(slots), len(rows), bias=False)
        # hypothesis -> class: a class score is the max of its hypotheses
        names = [n for n, _ in rows]
        self.groups = [[h for h, n in enumerate(names) if n == c] for c in ["IR", "B", "OR"]]
        # 6) logits: Normal = constant TAU, faults = their score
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
        # dimensionless envelope: modulation relative to the mean envelope level,
        # so the z-score does not depend on sensor gain or band energy
        e = e / (e.mean(dim=-1, keepdim=True) + ENV_FLOOR)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.reshape(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)   # |X(f)|
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        hs = self.harm(g)                               # (B, K, n_hypotheses)
        hs = hs.max(dim=1).values                       # best band
        sc = torch.stack([hs[:, grp].max(dim=1).values for grp in self.groups], dim=1)  # (B, 3)
        out = self.head(sc)
        return (out, sc) if return_scores else out
