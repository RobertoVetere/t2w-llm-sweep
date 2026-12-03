"""Axlebox bearing network, iteration 1 (written by reasoning from bearing physics; nothing fitted).

Pipeline (all weights fixed at construction from formulas, see comments):
  Conv1d band-pass bank (+h/-h pairs) -> ReLU -> 1x1 Conv (pair sum = |y|, full-wave rectification)
  -> AvgPool1d (low-pass + decimation: envelope at 3000 Hz)
  -> mean removal, Hann window, DFT magnitude over the WHOLE 4 s window (0.25 Hz resolution)
  -> per fault line: peak in a tolerance window / local median noise floor (scale-free SNR)
  -> bits of SNR above the noise-only 1 % false-alarm level of that window
  -> weighted mean over each fault family (class score), max over bands
  -> logits [Normal = TAU, IR, B, OR]

Main changes with respect to v1 (see REASONING_iter1.md):
  * v1 normalised the envelope spectrum with LayerNorm whose eps (1e-5) is far larger than the variance of the
    spectrum of an axlebox accelerometer (~1e-9), so its "z-score" was really an absolute amplitude and every fault
    line was scored near 0. Here the line strength is a ratio to the local median floor: independent of gain/units.
  * The 0.5 s chunks of v1 give 2 Hz resolution, too coarse at a few hundred rpm (FTF ~ 1.4 Hz at 200 rpm).
    The whole 4 s window is analysed at once (0.25 Hz).
  * The frequency grid is built from the shaft speed and fault_orders() and spans 200-2000 rpm (envelope rate
    raised to 3000 Hz so 3xBPFI at 2000 rpm, ~880 Hz, is still resolvable).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass

FS = 48000
TAPS = 255
# Envelope decimation: 48000/16 = 3000 Hz. Highest line used is 3xBPFI at 2000 rpm (~ 3*8.8*33.3 = 880 Hz for the
# axlebox bearing, up to ~ 3*5.4*33.3 = 540 Hz for a 9-ball 6205); a 3000 Hz envelope keeps that below 0.4*rate.
POOL = 16
FENV = FS / POOL
FMAX_FRAC = 0.4        # usable envelope band: the AvgPool(16) sinc response is still > 0.75 at 0.4*FENV
FMIN_HZ = 1.0          # lines below 1 Hz are within the Hann/DC leakage of a 4 s window (4 bins) -> not used
ZPAD = 2               # zero-padding x2: halves scalloping loss (max -1.4 dB -> -0.4 dB) of lines between bins
# Demodulation bands: same resonance bands as v1 (structure/sensor resonances of the housing are unknown a priori,
# so the band in which the impacts excite a resonance is chosen by the max over bands, as in v1).
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
# Frequency tolerance of a fault line: rolling elements slip on the races (cage speed typically 1-2 % below
# kinematic) and the axle speed reported by the odometry is itself ~0.5 % uncertain -> 1.5 % of the line, plus one
# true DFT bin (1/T) for the finite resolution.
SLIP = 0.015
# Local noise floor: median of the envelope spectrum within +-1.5 shaft orders of the line. Wide enough (> 2x the
# tolerance) to be dominated by noise bins, narrow enough to follow the slope of the floor; it contains at most the
# line and its two +-1x sidebands, i.e. far fewer than half the bins, so the median is not pulled up by them.
NOISE_HALF_ORDERS = 1.5
# Noise-only false-alarm probability per line used to set the detection level (1 %).
ALPHA = 0.01
# Decision threshold (logit of Normal): a fault family is declared when its lines are on average 1 bit (x2) above
# their own 1 % noise-only detection level, i.e. ~ x6-7 the local floor. A single chance line in a healthy window
# carries at most weight 1/sum(w) (<= 0.4) of the family, so it cannot reach this level alone.
TAU = 1.0
CLASSES = ["Normal", "IR", "B", "OR"]


def families(fr):
    """Fault lines (Hz, weight) per class, from fault_orders() and the shaft rate fr (Hz).

    IR: the inner race turns with the axle, so the defect passes through the load zone once per revolution: the
        BPFI impact train is amplitude-modulated at 1x -> BPFI and its +-1x sidebands carry equal weight (the
        central line can even be weaker than the sidebands); 2xBPFI (+-1x) as harmonic support.
    OR: the outer race is fixed in the housing, defect permanently in the load zone: unmodulated BPFO series.
    B : a damaged roller hits both races once per spin -> 2xBSF dominates; BSF appears through asymmetry; the roller
        is carried through the load zone at cage speed -> FTF sidebands of 2xBSF; 4xBSF as harmonic support.
    Weights: 1 for the defining lines, 0.5 for the first harmonic group, 0.25 for higher harmonics (a typical
    impact train decays with harmonic number because the resonance-excited pulses have finite width).
    Third field: True for the defining lines of the family (weight-1 or the fundamental group). The other lines
    (harmonics, cage sidebands) are produced by the same impact train, so their evidence is capped at that of the
    defining group: a line that merely coincides with another fault's family (e.g. 2xBSF+FTF = BPFI-3x and
    3xBPFO ~ 2xBPFI+1x for this axlebox) cannot by itself vote for a fault whose own fundamental is absent."""
    o = fault_orders()
    bpfi, bpfo, bsf, ftf = o["bpfi"] * fr, o["bpfo"] * fr, o["bsf"] * fr, o["ftf"] * fr
    return {
        "IR": [(bpfi, 1.0, True), (bpfi - fr, 1.0, True), (bpfi + fr, 1.0, True),
               (2 * bpfi, 0.5, False), (2 * bpfi - fr, 0.25, False), (2 * bpfi + fr, 0.25, False),
               (3 * bpfi, 0.25, False)],
        "B": [(2 * bsf, 1.0, True), (bsf, 0.5, True), (2 * bsf - ftf, 0.5, False), (2 * bsf + ftf, 0.5, False),
              (4 * bsf, 0.25, False)],
        "OR": [(bpfo, 1.0, True), (2 * bpfo, 0.5, False), (3 * bpfo, 0.25, False)],
    }


class Net(nn.Module):
    def __init__(self, rpm, n_samples=192000):
        super().__init__()
        K = len(BANDS)
        self.K = K
        fr = rpm / 60.0
        # 1) band-pass bank, channel 2k = +h_k, 2k+1 = -h_k (ReLU of both then sum = |y|)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
        L = (n_samples - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        nfft = ZPAD * L
        self.nfft = nfft
        df = FENV / nfft                       # bin spacing of the padded DFT
        dft = FENV / L                         # true resolution 1/T
        nb = nfft // 2 + 1
        fmax = FMAX_FRAC * FENV
        # 2) gather indices: for each line a tolerance window (peak) and a noise window (median)
        half_noise = int(round(NOISE_HALF_ORDERS * fr / df))
        fam = families(fr)
        tol_idx, noise_idx, lines_cls, lines_w, n_eff, lines_def = [], [], [], [], [], []
        for c, name in enumerate(["IR", "B", "OR"]):
            for f0, wt, is_def in fam[name]:
                lo_n, hi_n = (f0 - NOISE_HALF_ORDERS * fr), (f0 + NOISE_HALF_ORDERS * fr)
                if lo_n < FMIN_HZ or hi_n > fmax:
                    continue                    # line (or its noise window) outside the usable envelope band
                tol = SLIP * f0 + dft
                i0 = int(round(f0 / df))
                it = np.arange(int(math.floor((f0 - tol) / df)), int(math.ceil((f0 + tol) / df)) + 1)
                tol_idx.append(it)
                noise_idx.append(np.arange(i0 - half_noise, i0 + half_noise + 1))
                lines_cls.append(c)
                lines_w.append(wt)
                lines_def.append(is_def)
                n_eff.append(max(1.0, 2 * tol / dft))   # independent bins searched (true resolution)
        T = max(len(t) for t in tol_idx)
        tol_pad = np.stack([np.concatenate([t, np.full(T - len(t), t[len(t) // 2])]) for t in tol_idx])
        self.register_buffer("tol_idx", torch.tensor(tol_pad, dtype=torch.long))       # (H, T)
        self.register_buffer("noise_idx", torch.tensor(np.stack(noise_idx), dtype=torch.long))  # (H, M)
        # Noise-only detection level: envelope-spectrum bins of band-limited noise are Rayleigh distributed; with the
        # amplitude expressed as a multiple k of the median, P(bin > k*median) = 2^(-k^2). The max of n independent
        # bins exceeds k with probability ~ n*2^(-k^2) = ALPHA  ->  k_alpha = sqrt(log2(n/ALPHA)).
        k_alpha = np.sqrt(np.log2(np.array(n_eff) / ALPHA))
        self.register_buffer("log2_kalpha", torch.tensor(np.log2(k_alpha), dtype=torch.float32))
        # 3) family weights (normalised per class over the lines that survive the band limit)
        H = len(lines_cls)
        Wc = np.zeros((3, H))
        for h, (c, wt) in enumerate(zip(lines_cls, lines_w)):
            Wc[c, h] = wt
        Wc /= np.maximum(Wc.sum(1, keepdims=True), 1e-12)
        # defining-group mask per class (D[c, h] = 1 if line h defines class c) and line->class map for the cap
        D = np.zeros((3, H)); C = np.zeros((H, 3))
        for h, (c, dflag) in enumerate(zip(lines_cls, lines_def)):
            D[c, h] = float(dflag)
            C[h, c] = 1.0
        self.register_buffer("def_mask", torch.tensor(D, dtype=torch.float32))
        self.register_buffer("line_cls", torch.tensor(C, dtype=torch.float32))
        self.register_buffer("is_def", torch.tensor(np.array(lines_def, dtype=np.float32)))
        self.harm = nn.Linear(H, 3, bias=False)
        # 4) head: Normal = constant TAU, fault logits = family scores
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4); bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            self.harm.weight.copy_(torch.tensor(Wc, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def line_bits(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                          # (B, K, L) envelope
        e = e[..., : self.L]
        e = (e - e.mean(-1, keepdim=True)) * self.hann        # remove DC (the mean envelope), window
        S = torch.fft.rfft(e, n=self.nfft).abs()              # (B, K, nb) envelope spectrum
        peak = S[..., self.tol_idx].amax(-1)                  # (B, K, H)
        floor = S[..., self.noise_idx].median(-1).values      # (B, K, H)
        snr = peak / floor.clamp_min(torch.finfo(S.dtype).tiny)   # scale-free: ratio to local floor
        # bits above the 1 % noise-only level of the window (0 if not detected)
        return torch.relu(torch.log2(snr) - self.log2_kalpha)

    def forward(self, x, return_scores=False):
        bits = self.line_bits(x)                              # (B, K, H)
        # strength of each family's defining group (max over its defining lines), then broadcast back to lines
        dmax = (bits.unsqueeze(-2) * self.def_mask).amax(-1)  # (B, K, 3)
        cap = dmax @ self.line_cls.T                          # (B, K, H)
        # non-defining lines: min(bits, cap) = bits - relu(bits - cap); defining lines unchanged
        bits = bits - (1 - self.is_def) * torch.relu(bits - cap)
        sc = self.harm(bits).amax(1)                          # family score, best band (max over K)
        out = self.head(sc)
        return (out, sc) if return_scores else out
