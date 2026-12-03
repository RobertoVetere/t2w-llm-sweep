"""Bearing network iter1 (railway axlebox), written by reasoning from bearing physics. No weight comes from data.

Root cause of the v1 miss (see REASONING_iter1.md): v1 z-scores the envelope spectrum with a parameter-free LayerNorm
whose eps = 1e-5 is NOT negligible for this accelerometer (envelope-spectrum magnitudes ~1e-4, variance ~1e-8 << eps),
so the "z-score" collapsed to (x - mean)/sqrt(eps) and every score shrank ~100x below TAU. v1 was amplitude-dependent.
On top of that, 0.5 s chunks give 2 Hz resolution (Hann main lobe +-4 Hz), poor for the ~10-60 Hz fault lines at the
few-hundred-rpm axle speeds of this line.

iter1 pipeline (all fixed, linear/max/median operations):
  Conv1d band-pass bank (+h/-h pairs) -> ReLU -> 1x1 pair sum (= |y|) -> AvgPool (envelope at 3000 Hz)
  -> remove mean, Hann window over the WHOLE 4 s window -> DFT (fixed linear map, torch.fft) -> |.|
  -> for each expected fault line: peak in a tolerance window / local median background (scale-free ratio r)
  -> evidence per line e = ln2 * r^2 - ln(m)   (Rayleigh-noise log p-value, Bonferroni for m bins searched)
  -> per class: sum of capped evidences over its harmonic series -> max over bands -> compare with Gamma threshold.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass, TAPS, FS

CLASSES = ["Normal", "IR", "B", "OR"]
WIN = 192000                                   # 4 s deployed window
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
# Same resonance bands as v1: the structural resonance excited by the impacts is unknown a priori and differs between
# axleboxes, so every band is demodulated and the best one is kept (max over bands, paid for in the threshold below).

POOL = 16
# Envelope rate 48000/16 = 3000 Hz (Nyquist 1500 Hz). Highest line used: 3*BPFI ~ 26.4 orders at 2000 rpm (33.3 Hz)
# = 881 Hz, plus 1% tolerance -> stays below Nyquist; the 16-sample boxcar has its first zero at 3000 Hz, so its
# attenuation at 900 Hz is < 1.3 dB, irrelevant because we use ratios to a local background.
FENV = FS / POOL
NFFT = 12000
# 12000 points at 3000 Hz -> bin spacing 0.25 Hz = 1 / (4 s): the natural resolution of the whole window. At 200 rpm
# (fr = 3.33 Hz) the lowest line used (BSF ~ 2.7 orders = 9 Hz) is still 36 bins from DC.

REL_TOL = 0.01
# Speed uncertainty + roller slip: kinematic frequencies of rolling bearings deviate ~1% from theory (slip, load angle).
ABS_TOL_BINS = 2
# Hann main lobe half-width is 2 bins: a line between bins still peaks within +-2 bins of its nominal position.

BG_Q = 1.25
# Local background = median of |spectrum| over [f0/1.25, f0*1.25] (constant-Q, +-~22%): wide enough to contain many
# bins (>= 16 at the lowest line at 200 rpm), narrow enough to follow the coloured (1/f-like) envelope background.
# The median is insensitive to the few fault lines that may fall inside it.

ALPHA = 1e-3
# Accepted false-alarm probability per 4 s window for the whole decision (all classes, all bands): one false alarm in
# ~1000 windows (~1 h of running) at the network level; a depot alarm normally needs persistence across windows anyway.

CAP_FRAC = 0.6
# A single spectral line may contribute at most 60% of the class threshold: a bearing defect produces a SERIES of
# impacts, hence a harmonic series (or sidebands); a single isolated line (a gear mesh, an electrical line, a wheel
# polygon order) that happens to coincide with one fault order must not trigger a fault alone. Two lines are needed.


def templates():
    """(class, [(order of shaft speed, weight)]). Physics of each defect:
    OR: outer race fixed in the load zone -> impacts at BPFO with constant amplitude -> clean harmonics 1,2,3 x BPFO.
    IR: inner race rotates through the load zone -> BPFI harmonics, amplitude-modulated by 1x -> sidebands BPFI +- 1.
    B : a rolling-element defect hits both races once per spin turn -> 2xBSF (and 4xBSF); its fundamental BSF appears
        through the cage modulation, weaker -> half weight.  (Same series as v1, OR and IR extended by one harmonic.)"""
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 1.0)],
    }


def gamma_isf(p, n):
    """x such that P(Gamma(n,1) > x) = p, n integer: survival e^-x sum_{k<n} x^k/k! (closed form), solved by bisection.
    Under healthy (Gaussian) noise |DFT| is Rayleigh, so ln2*r^2 (r = amplitude / median) is Exp(1) and the sum of the
    n per-line evidences of a class is at most Gamma(n, 1)."""
    lo, hi = 0.0, 200.0
    for _ in range(200):
        x = 0.5 * (lo + hi)
        s = math.exp(-x) * sum(x ** k / math.factorial(k) for k in range(n))
        lo, hi = (x, hi) if s > p else (lo, x)
    return 0.5 * (lo + hi)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass bank: channel 2k = +h_k, 2k+1 = -h_k (windowed-sinc, unit energy, same as v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) ReLU(+y) + ReLU(-y) = |y| (rectification, the demodulation step of envelope analysis)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        df = FENV / NFFT
        nb = NFFT // 2 + 1
        # 3) expected lines: search window (indices) and local background window, per (class, line)
        tpl = templates()
        allw = {c: np.array([wt for _, wt in tpl[c]]) / max(wt for _, wt in tpl[c]) for c in tpl}
        allf = [(c, m * fr, wn) for c in tpl for (m, _), wn in zip(tpl[c], allw[c])]
        self.lines = []                                  # (class index, weight, search idx, bg idx, ln m)
        for ci, c in enumerate(["IR", "B", "OR"]):
            wts = np.array([wt for _, wt in tpl[c]])
            wts = wts / wts.max()                        # strongest expected line has weight 1
            for (mult, _), wt in zip(tpl[c], wts):
                f0 = mult * fr
                tol = REL_TOL * f0 + ABS_TOL_BINS * df
                s_idx = np.where(np.abs(np.arange(nb) * df - f0) <= tol)[0]
                # A line of ANOTHER class whose search window overlaps this one (|dg| <= tol_a + tol_b ~ 2 tol) makes the
                # two classes indistinguishable at that frequency for this geometry and speed: the weaker of the two
                # lines is dropped (both if equally weighted), so a primary line is never sacrificed for a sideband.
                # Decided from fault_orders() and rpm only.
                clash = any(abs(g - f0) <= 2 * tol and gw >= wt for cc, g, gw in allf if cc != c)
                if clash or f0 + tol >= FENV / 2 or f0 - tol <= 2 * df:
                    continue
                b_idx = np.where((np.arange(nb) * df >= f0 / BG_Q) & (np.arange(nb) * df <= f0 * BG_Q))[0]
                self.lines.append((ci, float(wt), torch.tensor(s_idx), torch.tensor(b_idx), math.log(len(s_idx))))
        # 4) class thresholds: weighted sum of n Exp(1) evidences <= Gamma(n) (weights <= 1); Bonferroni over
        #    3 classes x K bands so that the total false-alarm probability per window is ALPHA.
        self.T = []
        for ci in range(3):
            n = sum(1 for l in self.lines if l[0] == ci)
            self.T.append(gamma_isf(ALPHA / (3 * K), max(n, 1)))
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                     # (B, K, L) envelope per band
        e = e - e.mean(-1, keepdim=True)                 # remove DC (mean envelope level)
        S = torch.fft.rfft(e * self.hann, n=NFFT).abs()  # envelope spectrum; scale-free from here on
        Bn = x.shape[0]
        sc = torch.zeros(Bn, self.K, 3)
        for ci, wt, s_idx, b_idx, lnm in self.lines:
            peak = S[..., s_idx].max(-1).values
            bg = S[..., b_idx].median(-1).values + 1e-30 * (1 + S.abs().amax(-1))  # guards an all-zero input
            r = peak / bg
            ev = torch.relu(math.log(2.0) * r ** 2 - lnm)   # -ln p of the line, Bonferroni over the m bins searched
            sc[..., ci] += wt * torch.clamp(ev, max=CAP_FRAC * self.T[ci])
        T = torch.tensor(self.T)
        return (sc / T).max(dim=1).values                 # (B, 3): evidence / threshold, best band

    def forward(self, x):
        z = self.scores(x)                                # 1.0 = exactly at the ALPHA false-alarm threshold
        normal = torch.ones(x.shape[0], 1)                # Normal wins unless some class exceeds its threshold
        return torch.cat([normal, z], dim=1)
