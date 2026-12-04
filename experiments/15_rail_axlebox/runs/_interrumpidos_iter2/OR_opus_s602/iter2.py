"""iter2: envelope-spectrum bearing network for a 4 s window (48 kHz, 192000 samples).

iter2 changes w.r.t. iter1 (which already classifies the 6 depot cases correctly):
  A. Shaft-harmonic guard.  On a railway axle the commonest periodic impact source is not the bearing but the
     wheel (wheel flats, polygonal / out-of-round wheels, rail-joint rhythm locked to the axle): they produce
     an impulse once per revolution, i.e. a dense comb of integer shaft harmonics k*fr in the envelope spectrum.
     For this bearing several template lines sit only 0.06-0.19 orders from an integer: BPFO=6.185 (6x),
     BPFI=8.815 (9x), BPFI-1=7.815 (8x), BPFI+1=9.815 (10x), 3*BPFI=26.44 (26x).  At the low speeds of this line
     the 1.5 % slip tolerance plus the Hann main lobe (+-2 bins = +-0.5 Hz) reaches those integers (BPFI vs 9x
     below ~850 rpm, 3*BPFI vs 26x below ~1100 rpm, BPFO vs 6x below ~490 rpm), so in iter1 a wheel flat would
     be reported as an IR (or OR) bearing fault.  iter2 removes from every line's search window the bins that
     belong to an integer shaft harmonic (inside its Hann main lobe, or nearer to it than to the fault line),
     and removes the main lobes of the shaft comb from the background median as well (at 200 rpm the comb
     occupies ~30 % of the bins and would bias the floor upwards, hiding weak faults).
  B. Cross-class ambiguity.  When the geometry is changed (other axleboxes, ball / cylindrical / spherical
     roller bearings), a template line of one class can coincide with a characteristic line of another class
     (e.g. SKF 6205: 2*BPFO=7.17 vs 3*BSF=7.07).  Such a line cannot vote for either class; its weight is set
     to 0 (unless that would leave the class with no line).  For the axlebox bearing no line is ambiguous, so
     this changes nothing here, but it prevents an OR fault being read as B (or vice versa) after a transfer.
iter1 header follows.

Changes w.r.t. the deployed system (t2w_base.Net = v1 on eight 0.5 s chunks, logits averaged):
  1. The whole 4 s window is analysed at once (0.25 Hz resolution, 8x more averaging of the
     envelope noise) instead of averaging logits of 0.5 s chunks.
  2. The background normalisation is scale-free: each harmonic amplitude is divided by the median
     of the envelope spectrum around it.  v1 used LayerNorm(eps=1e-5) on spectra whose variance is
     ~1e-8 for this accelerometer, so eps dominated and the "z-score" became a raw amplitude
     (case 0 scored 0.5 against a threshold of 3 although its BPFO line is 30x the floor).
  3. Envelope sampled at 3 kHz (POOL=16) so that the highest template frequency (3*BPFI) stays below
     the envelope Nyquist up to 2000 rpm for any of the target bearings.
Everything else (bands, templates, Normal-as-constant decision) follows v1.
Fault frequencies come from t2w_base.fault_orders(); nothing is fitted to data.
"""
import math
import numpy as np
import torch
import torch.nn as nn

import t2w_base
from t2w_base import fault_orders, bandpass, FS, TAPS, BANDS

WIN = 192000                     # 4 s at 48 kHz (deployment window)
POOL = 16                        # envelope at 48000/16 = 3000 Hz -> Nyquist 1500 Hz.  Highest template line is
                                 # 3*BPFI <= 3*~10 orders * 33.3 Hz (2000 rpm) ~ 1000 Hz < 1500 Hz.
FENV = FS / POOL
REL_TOL = 0.015                  # rolling elements slip 1-2 % on a loaded race (cage speed < kinematic), so a
                                 # fault line may sit up to ~1.5 % from its kinematic frequency.
ORD_LO = 0.5                     # background region starts at 0.5x shaft: below it the envelope spectrum is
                                 # dominated by the DC leakage of the Hann window and slow load variations.
BG_HALF_ORD = 1.5                # local background = median of the spectrum within +-1.5 shaft orders of each
                                 # line: wide enough (hundreds of bins at 0.25 Hz) for a stable median, narrow
                                 # enough to follow the slope of the envelope spectrum; it contains only a few
                                 # discrete lines (fault/shaft harmonics), which a median ignores.
BG_MIN_BINS = 64                 # ...but never fewer than 64 bins per side: the relative std of a median of m
                                 # Rayleigh samples is ~0.6/sqrt(m) (~5 % for m = 128), and since the statistic uses
                                 # t**2 a 5 % floor error moves it by only ~10 % (matters at 200 rpm, where 1.5 orders
                                 # is only 20 bins).
# Per-line statistic and decision threshold.
# For noise only, the envelope-spectrum magnitude is Rayleigh distributed and median = sigma*sqrt(2 ln 2), so
# for a ratio t = |S|/median:  P(|S| > t*median) = 2**(-t**2).  The peak of a line is the max over its n tolerance
# bins, so P(peak > t*median) ~ n * 2**(-t**2).  The line statistic is therefore
#     z = t**2 - log2(n)      [bits of surprise = -log2 of the false-alarm probability of that line]
# which, under noise, is ~ exponential with mean 1/ln2 = 1.44 bits whatever the speed or tolerance width
# (a raw ratio threshold is not: the tolerance window grows with rpm, so the noise max grows with rpm).
# Class score = weighted mean of z over its lines.  For a 2-line class under noise the sum is Gamma(2, 1.44 bits):
# P(mean > 8 bits) = P(sum > 16) = e^-11.1 * 12.1 ~ 2e-4, times 15 tests (5 bands x 3 classes) ~ 0.3 % false alarms.
# A clear fault line is 5-30x the floor (25-900 bits), a weak one 3.5-4x on two lines still gives ~10 bits.
TAU = 8.0
MAIN_LOBE_BINS = 2               # Hann window main lobe is +-2 bins: a discrete line (e.g. a shaft harmonic) owns
                                 # the bins within 2 bins of its frequency; outside, its leakage is < -31 dB.
NSHAFT_MAX = 64                  # shaft comb considered up to the highest template line (+ margin); 64 orders is
                                 # above 3*BPFI + 1 for any rolling bearing with up to ~20 elements.
CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """Same harmonic choice as v1 (lines chosen not to overlap between classes)."""
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) band-pass filter bank, channels (+h, -h) per band -> ReLU -> pair sum = |y| (full-wave rectifier)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        # 2) low-pass + decimation of the rectified signal -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        df = FENV / L                                    # envelope-spectrum bin spacing (~0.25 Hz)
        fbin = np.arange(L // 2 + 1) * df
        # 3) per line: bins within tolerance (one-hot gather) and local background bins (averaging mask)
        tpl = templates()
        o = fault_orders()
        # integer shaft harmonics (Hz) and the bins in their Hann main lobes
        shaft = np.arange(1, NSHAFT_MAX + 1) * fr
        dist_shaft = np.min(np.abs(fbin[:, None] - shaft[None, :]), axis=1)      # distance to nearest k*fr
        in_shaft_lobe = dist_shaft <= MAIN_LOBE_BINS * df
        # characteristic lines of each class (orders), used to detect cross-class coincidences (change B):
        # outer race k*BPFO, inner race k*BPFI and its shaft sidebands, roller 2k*BSF (a roller defect hits both
        # races, so even multiples dominate) and k*BSF.
        family = {
            "OR": [k * o["bpfo"] for k in (1, 2, 3)],
            "IR": [k * o["bpfi"] for k in (1, 2, 3)] + [o["bpfi"] - 1, o["bpfi"] + 1],
            "B": [k * o["bsf"] for k in (1, 2, 3, 4)],
        }
        slots, bgs, harm_w = [], [], []
        for c in ["IR", "B", "OR"]:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = REL_TOL * f0 + df                  # slip + one bin of picket-fence error
                near = np.abs(fbin - f0) <= tol
                # change A: drop bins owned by an integer shaft harmonic (main lobe, or nearer to k*fr than to f0)
                own = near & ~in_shaft_lobe & (np.abs(fbin - f0) < dist_shaft)
                idx = np.where(own)[0]
                if len(idx) == 0:                        # line coincides with a shaft harmonic: keep the bins
                    idx = np.where(near)[0]              # (cannot be separated; better than no test)
                if len(idx) == 0:                        # above Nyquist: point at the nearest bin (never for 200-2000 rpm)
                    idx = np.array([np.argmin(np.abs(fbin - f0))])
                slots.append(idx)
                half = max(BG_HALF_ORD * fr, BG_MIN_BINS * df)
                lo = max(f0 - half, ORD_LO * fr)
                bgm = (fbin >= lo) & (fbin <= f0 + half)
                bg = np.where(bgm & ~in_shaft_lobe)[0]    # floor = noise, not the deterministic shaft comb
                if len(bg) < BG_MIN_BINS:
                    bg = np.where(bgm)[0]
                bgs.append(bg)
                # change B: a line that coincides (within both slip tolerances + main lobe) with a characteristic
                # line of another class is ambiguous and gets no vote
                amb = False
                for c2, lines in family.items():
                    if c2 == c:
                        continue
                    for m2 in lines:
                        f2 = m2 * fr
                        if abs(f2 - f0) <= REL_TOL * (f0 + f2) + MAIN_LOBE_BINS * df:
                            amb = True
                hw.append(0.0 if amb else wt)
            if sum(hw) == 0:                             # every line ambiguous: fall back to the v1 weights
                hw = [wt for _, wt in tpl[c]]
            harm_w.append(np.array(hw) / np.sum(hw))
        # log2(number of independent tolerance bins) of each line: the look-elsewhere correction above
        self.register_buffer("log2n", torch.tensor([math.log2(max(len(i), 1)) for i in slots], dtype=torch.float32))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        self.slot_idx = [torch.tensor(s) for s in slots]
        G = torch.zeros(len(slots) * S, len(fbin))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0      # pad by repeating (max is unaffected)
        self.register_buffer("G", G)
        # background bins as padded index lists (median over them)
        Bm = max(len(b) for b in bgs)
        BI = torch.zeros(len(bgs), Bm, dtype=torch.long)
        BM = torch.zeros(len(bgs), Bm, dtype=torch.bool)
        for s, b in enumerate(bgs):
            BI[s, :len(b)] = torch.tensor(b)
            BM[s, :len(b)] = True
        self.register_buffer("BI", BI)
        self.register_buffer("BM", BM)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 4) logits: Normal = constant TAU (bits), faults = their score (bits)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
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
        x = x[:, :, :WIN]
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))[:, :, :self.L]                 # (B, K, L) envelope
        e = e - e.mean(-1, keepdim=True)                            # remove DC before the DFT
        spec = torch.fft.rfft(e * self.hann, dim=-1).abs()          # (B, K, L/2+1) envelope spectrum
        peak = torch.matmul(spec, self.G.t()).view(B, self.K, self.nh, self.S).amax(-1)   # (B, K, nh)
        bgv = spec[:, :, self.BI]                                    # (B, K, nh, Bm)
        bgv = torch.where(self.BM, bgv, torch.full_like(bgv, float("nan")))
        med = torch.nanmedian(bgv, dim=-1).values                    # local noise floor per line
        ratio = peak / (med + 1e-30)                                 # scale-free: x/floor, independent of sensor gain
        z = ratio ** 2 - self.log2n                                  # bits of surprise per line (see TAU)
        sc = self.harm(z)                                        # (B, K, 3) weighted mean over harmonics
        return sc.amax(dim=1)                                        # best band (resonance excited by the fault)

    def forward(self, x):
        return self.head(self.scores(x))
