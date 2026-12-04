"""Bearing diagnosis network, iteration 2 (railway axlebox, 4 s windows at 48 kHz).

Iteration 2 = iteration 1 + a constant-false-alarm-rate (CFAR) correction of every line: the peak found in a search
window of n bins is divided by the peak that background noise alone would produce in n bins (the median of the
maximum of n Rayleigh amplitudes, relative to the Rayleigh median). In iteration 1 the search windows widen with speed
(slip tolerance = 1 % of the line frequency), so at 2000 rpm a window holds ~70 bins and noise alone gives ~2.4x the
median, against ~1.5x at 200 rpm: healthy scores rose with speed and crossed the threshold. The threshold is now an
excess over the noise maximum, i.e. the same false-alarm probability at every speed and for every line.

Same physics as v1 (band-pass filter bank -> rectification -> low-pass/decimation = envelope -> envelope spectrum ->
look for the fault-frequency combs), but rebuilt for low axle speeds and for the 4 s deployment window:

  * The envelope spectrum is taken over the WHOLE 4 s window (resolution 1/T = 0.25 Hz) instead of averaging logits of
    eight 0.5 s chunks (2 Hz resolution, Hann main lobe +-4 Hz, i.e. +-0.5 shaft orders at 500 rpm, so the BPFI line,
    its +-1x sidebands and the shaft harmonics smeared into each other and into the noise estimate).
  * Frequencies are placed in SHAFT ORDERS (multiples of rpm/60) and taken from t2w_base.fault_orders(), so the same
    code works for any geometry and for 200-2000 rpm.
  * (it.1: global; it.2: local, see REF_ORD) The background is estimated with a MEDIAN of the envelope spectrum (robust: a fault comb with many sidebands does
    not inflate it), instead of v1's mean/std z-score, which the IR comb itself inflated.
  * A template line is used only if it cannot be confused with a line of another class or with a shaft harmonic
    (e.g. on the FAG 22205 4xBSF = 10.803 coincides with BPFI+2x = 10.815, so 4xBSF is dropped from the B template).
  * Score of a class = weighted mean of log(peak / median) over its lines (a geometric mean of the peak-to-background
    ratios): a whole comb must rise, a single stray line cannot fire a class.

All weights are fixed by formulas below; nothing is fitted.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass, FS, TAPS

WIN_DEPLOY = 192000                      # 4 s at 48 kHz
T_WIN = WIN_DEPLOY / FS                  # 4 s -> spectral resolution 1/T = 0.25 Hz
# Analysis bands: those of v1 (resonances of housing/sensor excited by impacts); unchanged.
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
# Envelope decimation 16 -> 3000 Hz envelope rate. Fault lines used go up to ~3*BPFI+1 orders (27.4 orders on the FAG
# 22205, ~34 orders on bearings with 20 rollers); at 2000 rpm (33.3 Hz) that is ~900-1150 Hz, so we need an envelope
# Nyquist of 1500 Hz (v1's 750 Hz would alias them).
POOL = 16
FENV = FS / POOL
# The AvgPool of length 16 is a sinc low-pass: at 0.35*FENV (1050 Hz) its gain is still ~0.82; lines above that
# frequency are attenuated and close to aliasing, so they are not used (FMAX_FRAC).
FMAX_FRAC = 0.35
# Rolling-element slip makes real fault frequencies deviate 1-2 % from kinematics; search +-1 % of the line plus one
# spectral bin (the Hann main lobe half-width is 2 bins, the peak is within one bin of the true frequency).
SLIP = 0.01
# Background: median of the envelope spectrum between 0.5 orders (below that the 1/f rise of the envelope and the cage
# order dominate) and the highest template line + 2 orders.
ORD_LO = 0.5
# Ratios are clipped to [1, RMAX]: a line below the background median is "absent" (log = 0), and one line cannot
# contribute more than log(RMAX) = log(10) (20 dB), so a single structural line coinciding with one template line cannot
# by itself push a class over threshold.
RMAX = 10.0
# Decision threshold on the geometric-mean peak/background ratio. For pure noise the envelope-spectrum amplitude is
# Rayleigh; its median is 1.18 sigma, and the maximum over the ~5-10 bins of a search window has median ~1.9-2x the
# spectral median (log ~0.7). A fault comb must stand on average 3.5x (~11 dB) above the background, i.e. well clear
# of what the max-over-window statistic gives on noise (the spread of the mean of >=3 such logs is ~0.2).
# Iteration 2: scores are now log(peak / expected noise maximum in that window) (see noise_max_ratio). Noise alone
# gives ~0 (half the windows below 1 -> clipped to 0, the other half small). A fault comb must stand on average 2x
# (6 dB) above the largest value noise would produce in its window: at 500 rpm (windows 5-20 bins, noise max
# ~1.5-2.1x median) this is the same ~3.5x-over-median requirement as iteration 1, and it no longer drifts with speed.
TAU = math.log(2.0)
# Hann window: equivalent noise bandwidth 1.5 bins, adjacent bins are correlated, so n bins hold ~n/1.5 independent
# Rayleigh amplitudes.
ENBW_HANN = 1.5
# Local-background half-width in shaft orders: wide enough that the narrow lines of a fault comb (one line per order at
# most, Hann main lobe +-2 bins, i.e. <= 1/3 of the bins even at 200 rpm where 1 order = 13 bins) cannot move the
# median much, narrow enough (4 orders = 13-130 Hz at 200-2000 rpm) that the background slope is negligible inside it.
REF_ORD = 2.0


def noise_max_ratio(n_bins):
    """Median of the max of n_eff i.i.d. Rayleigh amplitudes divided by the Rayleigh median.
    P(max < a) = (1 - exp(-a^2 / 2 s^2))^n = 1/2  ->  a^2 = -2 s^2 ln(1 - 2^(-1/n));  Rayleigh median^2 = 2 s^2 ln 2."""
    ne = max(n_bins / ENBW_HANN, 1.0)
    return math.sqrt(-math.log(1.0 - 0.5 ** (1.0 / ne)) / math.log(2.0))


def class_templates(o):
    """Lines (order, weight, tolerance-base order) per class, from bearing kinematics.
    IR: inner race rotates with the axle -> defect passes through the load zone once per revolution -> BPFI harmonics
        with +-1x sidebands (amplitude modulation at shaft rate).
    B:  a roller defect hits both races -> 2xBSF and its harmonics, plus BSF itself (asymmetric hits) and +-FTF
        sidebands (the roller is carried through the load zone by the cage).
    OR: outer race is fixed in the load zone -> BPFO and harmonics, no modulation.
    Carriers weight 1, third harmonic and sidebands weight 0.5 (they are weaker in envelope spectra)."""
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    return {
        "IR": [(bpfi, 1.0, bpfi), (2 * bpfi, 1.0, 2 * bpfi), (3 * bpfi, 0.5, 3 * bpfi),
               (bpfi - 1, 0.5, bpfi), (bpfi + 1, 0.5, bpfi), (2 * bpfi - 1, 0.5, 2 * bpfi), (2 * bpfi + 1, 0.5, 2 * bpfi)],
        "B": [(2 * bsf, 1.0, 2 * bsf), (4 * bsf, 1.0, 4 * bsf), (bsf, 0.5, bsf),
              (2 * bsf - ftf, 0.5, 2 * bsf), (2 * bsf + ftf, 0.5, 2 * bsf)],
        "OR": [(bpfo, 1.0, bpfo), (2 * bpfo, 1.0, 2 * bpfo), (3 * bpfo, 0.5, 3 * bpfo)],
    }


def foreign_lines(o, cls, max_order):
    """Every line that can be present in the envelope spectrum and is NOT evidence for class `cls`: shaft harmonics
    (runout, wheel out-of-round, imbalance: present on healthy axleboxes) and the full comb of the other classes,
    including sidebands up to +-2 (a template line falling on any of them is ambiguous).
    Each entry is (order, slip base order, strong). Shaft harmonics have slip base 0 (no slip). `strong` = False only
    for the +-2x sidebands of BPFI, which are second-order modulation products and much weaker than carriers."""
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    lines = [(float(n), 0.0, True) for n in range(1, int(max_order) + 3)]
    if cls != "IR":
        lines += [(k * bpfi + m, k * bpfi, abs(m) < 2) for k in (1, 2, 3) for m in (-2, -1, 0, 1, 2)]
    if cls != "B":
        lines += [(k * bsf, k * bsf, True) for k in (1, 2, 3, 4, 6)]
        lines += [(2 * bsf + m * ftf, 2 * bsf, True) for m in (-1, 1)]
    if cls != "OR":
        lines += [(k * bpfo, k * bpfo, True) for k in (1, 2, 3)]
    return lines


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0                                  # shaft frequency (Hz)
        K = len(BANDS)
        self.K = K
        df = 1.0 / T_WIN                                 # spectral bin (Hz)
        # 1) band-pass filter bank as pairs +h/-h, ReLU, pair sum = |band signal| (full-wave rectification), as v1
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 2) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN_DEPLOY - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        fbin = np.fft.rfftfreq(L, 1.0 / FENV)            # frequency of each DFT bin (Hz)
        dfb = fbin[1]                                     # = FENV / L ~ 0.25 Hz
        fmax = FMAX_FRAC * FENV
        o = fault_orders()
        tpl = class_templates(o)
        # 3) keep only unambiguous lines below fmax; build gather windows (bin index lists) per line
        win_idx, line_w, line_cls, self.kept = [], [], [], {}
        max_used = 0.0
        for c, cname in enumerate(["IR", "B", "OR"]):
            kept = []
            for order, wt, base in tpl[cname]:
                f0, tol = order * fr, SLIP * base * fr + dfb
                if f0 + tol > fmax or order < ORD_LO + 0.5:
                    continue
                clash = False
                idx = np.where(np.abs(fbin - f0) <= tol)[0]
                for fo, fbase, strong in foreign_lines(o, cname, 3 * o["bpfi"] + 3):
                    if fbase == 0.0:
                        # shaft harmonic: a fixed line (no slip) whose Hann main lobe covers +-2 bins. Remove those
                        # bins from the search window; if the fault line itself is within them, it is ambiguous.
                        if abs(fo * fr - f0) <= 2 * dfb:
                            clash = True
                            break
                        idx = idx[np.abs(fbin[idx] - fo * fr) > 2 * dfb]
                    else:
                        # another class's fault line: both may slip, so the two search windows must not overlap
                        tol_o = SLIP * fbase * fr + dfb
                        if abs(fo * fr - f0) <= tol + tol_o:
                            if strong:          # a carrier / first sideband of another class: unusable
                                clash = True
                                break
                            # only a weak +-2x BPFI sideband may sit here: keep the line, but trust it 4x less (a
                            # second sideband of a load-zone-modulated comb is roughly a quarter of the carrier, and
                            # dropping it can leave a class with no lines at all, e.g. OR of a 6205 at 200 rpm)
                            wt = wt * 0.25
                if clash or len(idx) == 0:
                    continue
                win_idx.append(idx); line_w.append(wt); line_cls.append(c)
                kept.append(round(order, 3))
                max_used = max(max_used, order)
            self.kept[cname] = kept
        S = max(len(i) for i in win_idx)
        # pad windows by repeating their last bin (max is unchanged)
        G = np.array([[i[min(q, len(i) - 1)] for q in range(S)] for i in win_idx], dtype=np.int64)
        self.register_buffer("gidx", torch.tensor(G.reshape(-1)))
        self.nl, self.S = len(win_idx), S
        # CFAR: per-line expected noise maximum (relative to the median) for that line's window length
        self.register_buffer("cfar", torch.tensor([noise_max_ratio(len(i)) for i in win_idx], dtype=torch.float32))
        # LOCAL background (iteration 2): for every line, the median of the envelope spectrum over +-REF_ORD shaft
        # orders around it (CFAR reference cells). The envelope-spectrum background is not flat: the envelope of a
        # band-limited noise of bandwidth W has a triangular spectrum falling to 0 at W (band 1-3 kHz: -50 % at 1 kHz),
        # and the AvgPool sinc rolls off towards FENV/2. A single global median over 0.5..(max line + 2) orders is
        # dominated by the high-frequency part at high speed, so low-order lines (BSF, 2xBSF) were compared against a
        # too-low reference (iteration 1 on healthy windows evaluated at 2000 rpm: B score 1.45 > TAU).
        # Same number of reference bins for every line (2*nref+1); the block is shifted to stay in [ORD_LO, fmax].
        nref = int(round(REF_ORD * fr / dfb))
        lo_b = int(np.searchsorted(fbin, ORD_LO * fr))
        hi_b = int(np.searchsorted(fbin, fmax))
        R = []
        for idx in win_idx:
            c0 = int(round(0.5 * (idx[0] + idx[-1])))
            start = min(max(c0 - nref, lo_b), hi_b - (2 * nref + 1))
            R.append(np.arange(start, start + 2 * nref + 1))
        self.register_buffer("ridx", torch.tensor(np.array(R, dtype=np.int64).reshape(-1)))
        self.nref = 2 * nref + 1
        # 4) per-class weighted mean of log ratios: rows normalised so each class score is a weighted average
        H = np.zeros((3, self.nl))
        for j, (c, wt) in enumerate(zip(line_cls, line_w)):
            H[c, j] = wt
        H /= np.maximum(H.sum(1, keepdims=True), 1e-12)
        self.harm = nn.Linear(self.nl, 3, bias=False)
        # 5) head: Normal = constant TAU, fault logits = class scores (as v1)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4); bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        B = x.shape[0]
        x = x[:, :, :WIN_DEPLOY]
        e = self.pool(self.absum(torch.relu(self.fb(x))))[..., : self.L]        # (B, K, L) envelope
        e = (e - e.mean(-1, keepdim=True)) * self.hann                          # remove DC, Hann window
        A = torch.fft.rfft(e, dim=-1).abs()                                     # envelope spectrum (fixed DFT)
        med = A.index_select(-1, self.ridx).view(B, self.K, self.nl, self.nref).median(-1).values + 1e-12
        g = A.index_select(-1, self.gidx).view(B, self.K, self.nl, self.S).amax(-1)   # peak in each search window
        r = torch.log(torch.clamp(g / (med * self.cfar), 1.0, RMAX))            # log excess over noise max, clipped
        sc = self.harm(r)                                                       # (B, K, 3)
        return sc.amax(1)                                                       # best band

    def forward(self, x):
        return self.head(self.scores(x))
