"""Network iteration 1 for the railway axlebox bearing (written by reasoning, no fitting).

What changed with respect to the deployed v1 (t2w_base.Net):
  * v1 cut the 4 s window into eight 0.5 s chunks.  At 500 rpm BPFO = 6.185 x 8.33 Hz = 51.5 Hz, and a 0.5 s
    Hann-windowed spectrum has a main lobe of +-4 Hz: the BPFO line, 6x shaft (50 Hz) and the noise are smeared
    together, and each chunk only contains ~25 impacts.  Here the envelope spectrum is computed ONCE over the whole
    4 s window (resolution 0.25 Hz, ~200 impacts at BPFO), which is what low axle speeds require.
  * v1 normalised with a z-score over the whole 5-600 Hz envelope spectrum.  A z-score is dominated by the strongest
    lines (the fault itself and its harmonics/sidebands inflate the std) and by the 1/f slope of the envelope
    spectrum, so a real BPFO line scored only ~0.2.  Here every candidate line is compared with the MEDIAN of its own
    neighbourhood of the spectrum (a robust local noise floor), giving a peak-to-floor ratio with a known noise
    distribution (Rayleigh, see TAU).
  * Bins at exact integer multiples of shaft speed are excluded from the fault windows: those lines come from
    wheel out-of-round, unbalance, misalignment, not from the bearing (bearing frequencies are non-integer orders
    and drift with roller slip).
  * OR template uses BPFO, 2xBPFO, 3xBPFO (a localised outer-race defect in the load zone is stationary and gives a
    long harmonic series of BPFO without sidebands).
Architecture: Conv1d band-pass bank -> ReLU pair -> 1x1 conv (|.|) -> AvgPool (envelope) -> fixed DFT (|rfft|)
  -> gather of peak windows / median of local floors -> weighted mean excess over the noise max -> max over bands -> logits.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass, FS

WIN = 192000                 # 4 s at 48 kHz, the deployed window
TAPS = 255                   # same band-pass FIR as v1 (Hamming windowed sinc)
POOL = 16                    # envelope rate 48000/16 = 3000 Hz -> Nyquist 1500 Hz.  The highest line used is
                             # 3 x BPFI; for a spherical roller bearing at 2000 rpm 3 x 8.8 x 33.3 = 880 Hz, plus its
                             # +-15 % floor window (~1015 Hz) stays below 1500 Hz.  (v1 used 32 -> 750 Hz Nyquist,
                             # too low for the upper end of the 200-2000 rpm range.)
FENV = FS / POOL
# Resonance bands as in v1 (the structural resonances of the housing that the impacts excite are unknown in advance,
# so several octave-like bands are demodulated and the best one is kept).  Below 1 kHz the signal is dominated by
# rigid-body / track / gear components, so it is not used.
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
CLASSES = ["Normal", "IR", "B", "OR"]

# Peak window half-width: speed is given per window but the rolling elements slip (typically 1-2 % for a loaded
# bearing), so a fault line can sit up to ~1 % from its kinematic value -> tol = 1 % of f0, but never less than one
# spectral bin (fs_env / L = 0.25 Hz for 4 s) so that the line cannot fall between bins.
SLIP = 0.01
# Local floor window: +-15 % of f0 (at least 3 Hz).  Wide enough to hold many bins for a stable median (>= 24 bins),
# narrow enough that the 1/f slope of the envelope spectrum is negligible inside it.  The median of a band that
# contains a handful of other lines (sidebands, other harmonics) is not moved by them.
FLOOR_REL, FLOOR_MIN_HZ = 0.15, 3.0
# Exclusion around integer shaft orders: half a bin on each side of k*fr (one bin total).
# Noise reference and TAU.  The envelope spectrum of broadband noise has Rayleigh-distributed bin magnitudes, for which
# P(|X| > R * median) = 2**(-R**2).  Each line is the max over a window of n bins, and n grows with speed (the slip
# window is 1 % of f0: 5 bins for BPFO at 500 rpm, ~50 bins for 3xBPFI at 2000 rpm).  The median of the max of n
# noise bins solves (1 - 2**(-R**2))**n = 1/2, i.e. R_n = sqrt(log2(n / ln 2)) (1.7 for n = 5, 2.5 for n = 50).
# This R_n is subtracted from each line's ratio (bias of the harmonic layer), so a class score is the weighted mean
# EXCESS of its lines over what pure noise would give, independent of speed and window size.
# TAU = 1 (one median unit of excess): for the worst window (n = 50) a noise line exceeds R_n + 1 = 3.5 with
# probability 50 * 2**(-12.2) = 1 %; the class score needs the weighted MEAN of 3-4 independent lines to exceed it,
# which for noise is orders of magnitude rarer, also after the max over 5 bands x 3 classes.
TAU = 1.0


def templates():
    """(class, [(order of shaft speed, weight)]); all orders come from fault_orders()."""
    o = fault_orders()
    return {
        # IR: the defect rotates with the shaft through the load zone -> BPFI and its harmonic, amplitude-modulated
        # at 1x -> sidebands BPFI +- 1 (half weight: they carry the modulation, not the impact rate itself).
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # B: a roller defect strikes both races once per spin -> 2xBSF dominates, 4xBSF its harmonic; BSF itself
        # (half weight) appears because the two races give unequal impacts.
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # OR: stationary defect in the load zone -> pure harmonic series of BPFO, equal weights.
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) band-pass bank, channel 2k = +h_k, 2k+1 = -h_k (ReLU of the pair then summed = |y|)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi, TAPS)[::-1]
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 2) low-pass + decimation of the rectified signal = envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # Hann window for the DFT (sidelobes -31 dB, so strong low-order lines do not leak into fault windows)
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        freqs = np.fft.rfftfreq(L, 1.0 / FENV)
        df = freqs[1]
        # integer shaft-order mask (True = bin allowed in a fault peak window)
        korder = np.round(freqs / fr)
        allowed = ~((korder >= 1) & (np.abs(freqs - korder * fr) <= df / 2 + 1e-9))
        tpl = templates()
        peak_idx, floor_idx, harm_w, rn = [], [], [], []
        for c in ["IR", "B", "OR"]:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = max(SLIP * f0, df)
                pk = np.where((np.abs(freqs - f0) <= tol) & allowed)[0]
                if len(pk) == 0:                      # line sits on an integer order: keep the nearest bin anyway
                    pk = np.array([int(np.argmin(np.abs(freqs - f0)))])
                half = max(FLOOR_REL * f0, FLOOR_MIN_HZ)
                fl = np.where((np.abs(freqs - f0) <= half) & (freqs > df))[0]
                peak_idx.append(pk)
                rn.append(math.sqrt(math.log2(max(len(pk), 1) / math.log(2))) if len(pk) > 1 else 1.0)
                floor_idx.append(fl)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))
        # pad index lists to a common length: the peak window by repetition (the max is unchanged), the floor window by
        # evenly resampling its own bins (keeps every part of the window equally represented, so the median is unbiased)
        P = max(len(p) for p in peak_idx)
        Q = max(len(f) for f in floor_idx)
        pk_mat = np.stack([np.resize(p, P) for p in peak_idx])
        fl_mat = np.stack([np.resize(f, Q) if len(f) == Q else f[np.linspace(0, len(f) - 1, Q).round().astype(int)]
                           for f in floor_idx])
        self.register_buffer("pk_idx", torch.tensor(pk_mat, dtype=torch.long))
        self.register_buffer("fl_idx", torch.tensor(fl_mat, dtype=torch.long))
        self.nh = len(peak_idx)
        # harmonic weighting (normalised weights per class -> class score is a weighted mean of ratios)
        H = np.zeros((3, self.nh))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        # bias = -(weighted noise reference): score = weighted mean of (ratio - R_n).  For n = 1 the median of a single
        # Rayleigh bin is the median itself -> R_1 = 1.
        hb = -H @ np.array(rn)
        self.harm = nn.Linear(self.nh, 3)
        # logits: Normal = constant TAU, fault c = its score
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.harm.bias.copy_(torch.tensor(hb, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        x = x[:, :, :WIN]
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                          # (B, K, L) envelope
        e = e[:, :, :self.L]
        e = e - e.mean(dim=-1, keepdim=True)                  # remove DC (mean envelope)
        S = torch.fft.rfft(e * self.hann, dim=-1).abs()       # fixed linear DFT + modulus: envelope spectrum
        Bn, K, F = S.shape
        nh, P = self.pk_idx.shape
        Q = self.fl_idx.shape[1]
        peak = S[:, :, self.pk_idx.reshape(-1)].view(Bn, K, nh, P).max(dim=-1).values
        floor = S[:, :, self.fl_idx.reshape(-1)].view(Bn, K, nh, Q).median(dim=-1).values
        ratio = peak / (floor + 1e-12)                        # peak-to-local-floor ratio per line
        sc = self.harm(ratio)                                 # (B, K, 3) weighted mean excess over noise per class
        return sc.max(dim=1).values                           # best resonance band

    def forward(self, x):
        return self.head(self.scores(x))
