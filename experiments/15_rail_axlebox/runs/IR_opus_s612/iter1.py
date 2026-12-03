"""Bearing network iter1 for railway axleboxes (4 s windows, 48 kHz, 192000 samples).

Hand-written from bearing physics and detection statistics; nothing is fitted to data.

Pipeline (all fixed, physically meaningful operations):
  1. Spectrum of the whole 4 s window (rfft).  Using the whole window instead of 0.5 s chunks gives a 0.25 Hz
     envelope-spectrum resolution and 8x more averaging per line: at a few hundred rpm the fault lines are only
     a few Hz apart from shaft-order lines, and a periodic fault line grows ~T while noise grows ~sqrt(T).
  2. Band-pass + analytic signal (Hilbert) per resonance band, done as a fixed spectral mask -> envelope |x_a(t)|.
  3. Envelope spectrum (rfft of the mean-removed, Hann-windowed envelope).
  4. Robust local background: median of the envelope spectrum in a relative window around every template line.
     The median (not mean/std as in v1) is not inflated by the fault's own comb of harmonics and sidebands.
  5. Each template line gives a "surprise" e = -ln P(background bin >= A) with A = line / local median, under a
     background of Rayleigh noise plus an exponential tail of healthy tonal clutter.
  6. Per class: sum of surprises over its harmonic family, with all lines moved together by a common speed/slip
     factor s (searched over +-1.5 %).  Lines that another fault family also produces are left out (ambiguous).
  7. The sum is converted to a significance (-ln p-value under the Gamma null), corrected for the number of
     tests (bands x speed factors).  Logit of a fault class = that significance; logit of Normal = ln(1/alpha).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders

FS = 48000                       # sampling rate of the axlebox accelerometer (Hz)
NWIN = 192000                    # 4 s window
T = NWIN / FS                    # 4 s -> envelope-spectrum bin = 1/T = 0.25 Hz
DF = 1.0 / T
# Resonance bands for demodulation (same physical choice as v1: housing/sensor resonances lie in the kHz range,
# far above the < 1 kHz structural / gear / track content; the top stops below Nyquist 24 kHz).
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
EDGE = 200.0                     # Hz, raised-cosine taper of the band edges (avoids ringing of a brick-wall mask)
SLIP = 0.015                     # +-1.5 % common factor on all fault lines: rolling-element slip is typically 1-2 %
                                 # and the axle-speed reading is not perfect; the same factor applies to every
                                 # harmonic/sideband of one fault (they come from one kinematic process).
BG_LO, BG_HI = 0.8, 1.25         # background window [0.8 f, 1.25 f]: envelope background varies slowly on a log-f
                                 # scale; +-~25 % holds many bins (>= 40 at the lowest line) for a stable median.
C_CLUT = 0.1                     # tonal-clutter tail: about 1 bin in 500 of a healthy envelope spectrum holds a line
A_CLUT = 1.0                     # >= 4x the median and ~1 in 10^4 >= 7x  ->  0.1*exp(-a/1.0) (chosen by inspection
                                 # of healthy axlebox spectra: lines from gears, wheel/rail and shaft harmonics).
                                 # It makes the surprise of a strong line grow like a (not a^2): one large isolated
                                 # line is weak evidence; a family of lines at the predicted positions is strong.
NBG = 64                         # bins sampled (evenly) inside each background window for the median
ALPHA = 1e-3                     # accepted false-alarm probability per window and class (1 in 1000 windows)


def class_families(o):
    """Template lines in shaft orders: (order, is_fundamental).
    IR: the inner race rotates with the shaft, so its defect passes through the load zone once per revolution ->
        BPFI harmonics amplitude-modulated at 1x shaft -> sidebands k*BPFI +- 1x.
    B : a defective roller hits both races once per spin -> 2*BSF is the main line (and its harmonic 4*BSF); the
        BSF itself appears because the two impacts differ; the roller travels with the cage -> sidebands +- FTF.
    OR: stationary outer race in the load zone -> pure BPFO harmonics, no modulation."""
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    return {
        "IR": [(bpfi, True), (2 * bpfi, False), (3 * bpfi, False), (bpfi - 1, False), (bpfi + 1, False),
               (2 * bpfi - 1, False), (2 * bpfi + 1, False)],
        "B": [(2 * bsf, True), (4 * bsf, False), (bsf, False), (2 * bsf - ftf, False), (2 * bsf + ftf, False)],
        "OR": [(bpfo, True), (2 * bpfo, False), (3 * bpfo, False)],
    }


def nuisance_family(o, omax):
    """Every line a fault of each class can produce up to the highest scored order omax (ambiguity check only).
    A real defect gives a train of short impacts, i.e. a full harmonic comb, not only the scored lines:
    IR: k*BPFI with shaft sidebands up to +-3x (load-zone modulation once per revolution), plus the 1x..3x shaft
        lines themselves (the modulation alone); B: k*BSF with +-FTF sidebands (the roller turns with the cage);
    OR: k*BPFO (stationary race, no modulation)."""
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    kk = lambda f0: range(1, int(omax / f0) + 2)
    return {
        "IR": [k * bpfi + m for k in kk(bpfi) for m in (-3, -2, -1, 0, 1, 2, 3)] + [1.0, 2.0, 3.0],
        "B": [k * bsf + m * ftf for k in kk(bsf) for m in (-1, 0, 1)],
        "OR": [k * bpfo for k in kk(bpfo)],
    }


def gamma_sf_log(x, h):
    """ln P(Gamma(h,1) > x) for integer h: sum of h independent Exp(1) surprises under pure noise."""
    x = torch.clamp(x, min=0.0)
    terms = torch.stack([k * torch.log(x + 1e-12) - math.lgamma(k + 1) for k in range(h)], 0)
    return -x + torch.logsumexp(terms, 0)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        o = fault_orders()
        fam = class_families(o)
        nui = nuisance_family(o, max(l for v in fam.values() for l, _ in v) + 1.0)
        self.classes = ["IR", "B", "OR"]
        nfreq = NWIN // 2 + 1
        f = np.arange(nfreq) * DF

        # ---- 1-2) band masks for the analytic signal: 2*X(f) inside the band (positive frequencies only)
        masks = np.zeros((len(BANDS), nfreq))
        for k, (lo, hi) in enumerate(BANDS):
            m = np.ones(nfreq)
            m[f < lo - EDGE] = 0.0
            m[f > hi + EDGE] = 0.0
            r = (f >= lo - EDGE) & (f < lo)
            m[r] = 0.5 - 0.5 * np.cos(np.pi * (f[r] - (lo - EDGE)) / EDGE)
            r = (f > hi) & (f <= hi + EDGE)
            m[r] = 0.5 + 0.5 * np.cos(np.pi * (f[r] - hi) / EDGE)
            masks[k] = 2.0 * m                     # factor 2: analytic signal keeps positive freqs doubled
        self.register_buffer("masks", torch.tensor(masks, dtype=torch.float32))
        self.register_buffer("hann", torch.tensor(np.hanning(NWIN), dtype=torch.float32))

        # ---- 6) template lines, ambiguity check and speed/slip search grid
        def tol_hz(fz):                            # half-width of a line's window: slip/speed + 2 bins of Hann leakage
            return SLIP * fz + 2 * DF
        self.idx, self.bg_idx, self.nlines, self.ntests, self.lines = {}, {}, {}, {}, {}
        for c in self.classes:
            lines = []
            for order, fund in fam[c]:
                fz = order * fr
                band_max = min(hi - lo for lo, hi in BANDS)
                if fz <= 2 * DF or fz * (1 + SLIP) >= band_max:
                    continue                       # below resolution or above the envelope bandwidth of a band
                ambiguous = False
                # a line that another fault family also produces is no evidence for this class.  Two lines are
                # confusable when they are closer than one search window (common speed/slip factor + 2 bins): the
                # absolute speed error moves both families together, so only one window, not two, separates them.
                for c2 in self.classes:
                    if c2 == c:
                        continue
                    for g in nui[c2]:
                        if g > 0 and abs(fz - g * fr) < tol_hz(max(fz, g * fr)):
                            ambiguous = True
                if ambiguous and not fund:         # fundamentals are always kept (they define the class)
                    continue
                lines.append(order)
            # speed factors: step so that the highest line moves <= 0.5 bin per step (max_pool over +-1 bin below
            # then makes the search lossless)
            fmax = max(lines) * fr
            nstep = int(math.ceil(2 * SLIP * fmax / (0.5 * DF))) + 1
            s = np.linspace(1 - SLIP, 1 + SLIP, nstep)
            idx = np.rint(np.outer(s, np.array(lines) * fr) / DF).astype(np.int64)      # (nstep, H)
            self.idx[c] = idx
            # background bins for each line (nominal frequency): NBG bins spread over [0.8 f, 1.25 f]
            bg = np.stack([np.rint(np.linspace(BG_LO * l * fr, BG_HI * l * fr, NBG) / DF).astype(np.int64)
                           for l in lines], 0)                                           # (H, NBG)
            self.bg_idx[c] = bg
            self.nlines[c] = len(lines)
            # tests: distinct bin positions of the highest line over the speed search (an upper bound on the number of
            # different line tuples) x bands; Bonferroni bound on the false alarm of the max over all of them
            self.ntests[c] = (2 * SLIP * fmax / DF + 1) * len(BANDS)
            self.lines[c] = lines
        # threshold on the corrected significance: Normal logit = ln(1/ALPHA)
        self.tau = math.log(1.0 / ALPHA)
        self.max_bin = int(max(b.max() for b in self.bg_idx.values()) + 2)

    def envelope_spectra(self, x):
        B = x.shape[0]
        x = x.reshape(B, -1)[:, :NWIN].float()
        x = x - x.mean(1, keepdim=True)
        X = torch.fft.rfft(x)                                         # (B, F)
        Xa = X.unsqueeze(1) * self.masks.unsqueeze(0)                 # (B, K, F)
        xa = torch.fft.ifft(torch.cat([Xa, torch.zeros_like(Xa[..., 1:NWIN - Xa.shape[-1] + 1])], -1), n=NWIN)
        env = xa.abs()                                                # envelope (B, K, N)
        env = env - env.mean(-1, keepdim=True)
        E = torch.fft.rfft(env * self.hann).abs()[..., :self.max_bin]  # envelope spectrum magnitude
        # max over +-1 bin: removes Hann scalloping loss for lines between bins (the 3 bins are accounted for as +ln3 in the tail probability)
        Em = nn.functional.max_pool1d(E.reshape(-1, 1, E.shape[-1]), 3, 1, 1).reshape(E.shape)
        return E, Em

    def class_scores(self, x):
        E, Em = self.envelope_spectra(x)
        out = []
        for c in self.classes:
            idx = torch.as_tensor(self.idx[c])                        # (S, H)
            bg = torch.as_tensor(self.bg_idx[c])                      # (H, NBG)
            med = E[..., bg].median(-1).values                        # (B, K, H) local noise median
            A = Em[..., idx] / med.unsqueeze(2).clamp_min(1e-20)      # (B, K, S, H) amplitude / median
            # Per-line surprise e = -ln P(background bin >= A) under a two-part background model:
            #  * Rayleigh noise floor: P(|E| > a*median) = 2^(-a^2)  (complex Gaussian bin; median = 1.177 sigma)
            #  * tonal clutter of a healthy axlebox (gear mesh, wheel/rail, traction lines, shaft harmonics) that
            #    lands in the slot by chance: P = C_CLUT * exp(-a / A_CLUT)  (exponential amplitude tail)
            # the max over 3 bins (max_pool above) multiplies the tail probability by 3.
            lp = torch.logaddexp(-math.log(2.0) * A ** 2, math.log(C_CLUT) - A / A_CLUT) + math.log(3.0)
            e = (-lp).clamp(min=0.0)
            tot = e.sum(-1)                                           # (B, K, S)
            sig = -gamma_sf_log(tot, self.nlines[c]) - math.log(self.ntests[c])   # corrected significance
            out.append(sig.amax(dim=(1, 2)))                          # best band and speed factor
        return torch.stack(out, 1)                                    # (B, 3) [IR, B, OR]

    def forward(self, x):
        with torch.no_grad():
            sc = self.class_scores(x)
            normal = torch.full_like(sc[:, :1], self.tau)            # Normal wins unless some class has p < ALPHA
            return torch.cat([normal, sc], 1)
