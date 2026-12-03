"""Bearing network, iteration 1 (railway axlebox, 4 s windows at 48 kHz).

Same physics as v1 (band-pass filter bank -> rectification -> envelope -> envelope spectrum -> comb of bearing
fault frequencies -> per-class evidence -> Normal vs fault), with three changes motivated by report_v1.md:

1. Scale invariance. v1 normalised the envelope spectrum with LayerNorm (eps = 1e-5). The axlebox accelerometer
   gives envelope-spectrum magnitudes of order 1e-5..1e-4, so the spectrum variance (~1e-10) is far below eps and the
   "z-score" collapses to ~0: every fault score was < 1 and the constant Normal logit (3.0) always won, even on case 0
   where BPFI stands 20-30x above the floor. Here the spectrum is divided by its own median (a robust noise-floor
   estimate), a dimensionless ratio that does not depend on sensor units or gain.
2. Frequency resolution. v1 ran on 0.5 s chunks (2 Hz resolution). At a few hundred rpm the shaft line is 3-8 Hz and
   BPFI +/- 1x sidebands are only fr apart, so 0.5 s blurs them and averages logits of 8 noisy chunks. Here the
   whole 4 s window is analysed at once (0.25 Hz bins), and all fault lines are expressed in shaft orders.
3. Robust noise floor. v1's z-score used mean/std over the spectrum; strong shaft harmonics (which an IR fault itself
   creates by load-zone modulation, and wheel flats create too) inflate the std and hide the fault lines. The median is
   insensitive to a few strong lines.

Every fault frequency comes from t2w_base.fault_orders(); harmonics that fall on an integer shaft order or on another
class's line (within the matching tolerance) are dropped automatically, so the comb stays unambiguous for any
geometry. Harmonics above the envelope band are dropped too (relevant at 2000 rpm).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass, FS, TAPS

WIN = 192000                       # 4 s at 48 kHz (deployed window)
# Resonance bands (same split as v1, which spans the usual housing/sensor resonances above the
# structural vibration of the bogie, < 1 kHz). Case 0 shows the fault in all of them.
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
POOL = 16                          # envelope at 48000/16 = 3000 Hz: Nyquist 1500 Hz covers 3xBPFI (~26 orders)
                                   # up to ~3400 rpm, so the 200-2000 rpm range keeps all harmonics.
FENV = FS / POOL
NYQ_USE = 0.8                      # use envelope lines only below 0.8 x Nyquist (AvgPool is a weak anti-alias filter)
FLOOR_ORD = 1.0                    # half-width (shaft orders) of the local noise-floor window
FLOOR_MIN = 20                     # ... but at least 20 bins each side (5 Hz at 4 s) so the median is stable at low rpm
ORD_LO = 0.2                       # lowest order used for the noise floor (below the cage frequency ~0.4 x)
SLIP = 0.015                       # +/-1.5 % frequency tolerance: rolling elements slip 1-2 % and the rpm
                                   # tag is a nominal value; v1 used 1 % + 1 Hz.
LOBE_BINS = 1.0                    # a line falls within +/-0.5 bin of a bin centre; +/-1 bin always catches its peak.
SHAFT_GUARD = 1.5                  # bins within 1.5 bins of an integer shaft order are masked out of fault windows:
                                   # the Hann response of a shaft line is still above -6 dB at 1 bin and falls
                                   # below ~-15 dB beyond 1.5 bins, so beyond that a shaft line cannot fake a fault line.
# Decision threshold on the per-class evidence (weighted mean of ln(peak / median floor)).
# Under Gaussian noise the envelope-spectrum magnitude is Rayleigh and P(|S| > k * median) = exp(-ln2 * k^2).
# For k = 3, p = 2e-3 per bin; with ~5 bins searched per harmonic, ~3 harmonics, 3 classes and 5 bands the chance that
# noise alone gives a geometric-mean peak ratio of 3 on every harmonic of a class is negligible, while a developed
# bearing fault gives ratios of 10 or more. So "Normal" logit = ln(3).
TAU = math.log(3.0)


def templates(o):
    """Per class: (order, weight). Physics:
    IR: BPFI and harmonics; the defect rotates through the load zone once per revolution, so BPFI is amplitude-modulated
        at 1x and shows sidebands BPFI +/- 1x (weight 0.5 each, they share the energy of the carrier).
    B:  a roller defect hits both races once per spin: 2xBSF is the main line, then 4xBSF; BSF itself is weaker (0.5);
        the defect is carried by the cage, so 2xBSF +/- FTF sidebands (0.5).
    OR: stationary defect in the load zone: unmodulated BPFO and its harmonics (2x, 3x weaker at 0.5)."""
    bi, bo, bs, ft = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    return {
        "IR": [(bi, 1.0), (2 * bi, 1.0), (3 * bi, 0.5), (bi - 1, 0.5), (bi + 1, 0.5)],
        "B":  [(2 * bs, 1.0), (4 * bs, 1.0), (bs, 0.5), (2 * bs - ft, 0.5), (2 * bs + ft, 0.5)],
        "OR": [(bo, 1.0), (2 * bo, 1.0), (3 * bo, 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) filter bank as +h / -h pairs, ReLU, pair sum = |band-passed signal| (as v1)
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
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        f = np.fft.rfftfreq(L, 1.0 / FENV)                  # envelope-spectrum bins (Hz)
        df = f[1]
        o_bins = f / fr                                     # bins in shaft orders
        o_max = NYQ_USE * (FENV / 2) / fr                   # highest usable order at this speed
        tpl = templates(fault_orders())

        def tol(order):                                     # matching half-width in orders
            return max(SLIP * order, LOBE_BINS * df / fr)

        all_lines = [(c, m) for c in tpl for m, _ in tpl[c]]
        slots, owner, wts = [], [], []
        for ci, c in enumerate(["IR", "B", "OR"]):
            for m, wt in tpl[c]:
                if m <= ORD_LO or m + tol(m) > o_max:
                    continue                                # outside the usable envelope band
                # drop lines that coincide with another class's line (ambiguous evidence)
                if any(c2 != c and abs(m - m2) <= tol(m) + tol(m2) for c2, m2 in all_lines):
                    continue
                # bins inside the tolerance window, minus bins dominated by an integer shaft order (imbalance,
                # wheel flats, 1x load-zone modulation): these lines are not bearing-specific evidence.
                near_shaft = (np.abs(o_bins - np.round(o_bins)) <= SHAFT_GUARD * df / fr) & (np.round(o_bins) >= 1)
                idx = np.where((np.abs(o_bins - m) <= tol(m)) & ~near_shaft)[0]
                if len(idx) == 0:
                    continue
                slots.append(idx); owner.append(ci); wts.append(wt)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, len(f)))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0    # one-hot gather, padded by repetition
        self.gather = nn.Linear(len(f), len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # per-class weighted mean of harmonic evidence (weights normalised per class)
        H = np.zeros((3, len(slots)))
        for s, (ci, wt) in enumerate(zip(owner, wts)):
            H[ci, s] = wt
        for ci in range(3):
            if H[ci].sum() > 0:
                H[ci] /= H[ci].sum()
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # local noise floor for each harmonic: median of the bins within +/-FLOOR_ORD shaft orders of the line
        # (at least +/-FLOOR_MIN bins). The background envelope spectrum is coloured (AvgPool roll-off, finite
        # duration of rail/track impacts), so a global median under-estimates the floor near the fault lines by
        # ~2x; a local window of +/-1 order still contains ~60 bins at 500 rpm, enough for a stable median, and
        # the few bins a fault line and its sidebands occupy cannot move a median.
        hw = max(int(round(FLOOR_ORD * fr / df)), FLOOR_MIN)
        cen = np.array([int(round(np.mean(ix))) for ix in slots])
        fi = cen[:, None] + np.arange(-hw, hw + 1)[None, :]
        fi = np.clip(fi, 1, len(f) - 1)                      # never use the DC bin (removed) in the floor
        self.register_buffer("floor_idx", torch.tensor(fi, dtype=torch.long))   # (nh, 2hw+1)
        # logits: Normal = TAU (threshold), fault c = evidence of class c
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4); bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for mod, v in [(self.fb, w), (self.absum, a), (self.gather, G), (self.harm, H), (self.head, Wh)]:
                mod.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):              # x: (B, 1, 192000)
        x = x[:, :, :WIN].float()
        e = self.pool(self.absum(torch.relu(self.fb(x))))  # (B, K, L)
        e = e - e.mean(dim=-1, keepdim=True)                  # remove DC of the envelope
        spec = torch.fft.rfft(e * self.hann, dim=-1).abs()          # envelope spectrum (B, K, F)
        floor = spec.index_select(-1, self.floor_idx).median(dim=-1, keepdim=True).values
        # dimensionless peak-to-floor ratio; the tiny absolute term only guards an all-zero input
        r = spec / (floor + 1e-30)
        lr = torch.log(r.clamp(min=1.0))              # ln(ratio), 0 for anything below the floor
        B = lr.shape[0]
        g = self.gather(lr).view(B * self.K, 1, -1)
        g = self.slotmax(g).view(B, self.K, self.nh)         # best bin inside each harmonic's tolerance window
        sc = self.harm(g).max(dim=1).values                  # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
