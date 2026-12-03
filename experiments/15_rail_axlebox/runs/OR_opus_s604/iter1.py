"""Bearing network for a railway axlebox, iteration 1 (written by reasoning from v1; nothing fitted).

Input x: (B, 1, 192000) = 4 s at 48 kHz, axle speed `rpm` given at construction.
Output logits (B, 4) in the order Normal, IR, B, OR.

Pipeline (all weights from formulas, see comments):
  Conv1d quadrature filter bank (cos/sin-modulated low-pass prototype per band)
  -> |analytic signal| = sqrt(I^2 + Q^2)            (envelope, no 2*fc rectification ripple)
  -> AvgPool1d(16)                                   (envelope at 3000 Hz)
  -> remove mean, Hann, |rFFT| over the WHOLE 4 s    (envelope spectrum, 0.25 Hz resolution)
  -> per fault harmonic: max over a slip-tolerance window, divided by the median of the local
     spectrum around it (scale-free "x median" line-to-floor ratio)
  -> weighted mean over the harmonics of each class -> max over bands
  -> logits: Normal = TAU, fault classes = their scores.

Changes with respect to v1 (see REASONING_iter1.md):
  1. v1 normalised with nn.LayerNorm (eps = 1e-5 on the variance, i.e. a std floor of 3e-3). The axlebox
     signals are ~100x smaller than the motor signals v1 was written for, so the envelope spectrum std
     (~1e-4) was swamped by eps and every z-score collapsed towards 0. The new normalisation is a ratio to
     the local median, which does not depend on the units/gain of the accelerometer.
  2. v1 analysed 0.5 s chunks (2 Hz resolution, ~4 shaft turns at 500 rpm). At low axle speeds the fault
     lines are a few Hz from shaft harmonics, so the whole 4 s window is analysed coherently (0.25 Hz).
  3. Envelope rate raised from 1500 Hz to 3000 Hz so that 3*BPFI at 2000 rpm (~880 Hz) is below Nyquist.
  4. Tolerance windows are slip-based (relative), and bins on integer shaft orders are masked (they come
     from wheel out-of-roundness / unbalance, not from the bearing).
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders

FS = 48000                      # sampling rate of the axlebox accelerometer (Hz)
WIN = 192000                    # 4 s window
TAPS = 255                      # FIR length: 5.3 ms, transition width ~ 4*FS/TAPS/2 ~ 380 Hz, << band widths
# Demodulation bands (same coverage as v1, 1-22 kHz): impacts from a localised defect excite structural
# resonances of the housing; which resonance is unknown a priori, so several bands are scanned and the best
# one is kept (max over bands).
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
POOL = 16                       # envelope sample rate 48000/16 = 3000 Hz -> Nyquist 1500 Hz > 3*BPFI*33.3 Hz
FENV = FS / POOL

# Slip: rolling elements of a loaded bearing slip 1-2 % with respect to pure-rolling kinematics
# (textbook value, Randall & Antoni 2011). The window around each nominal fault frequency is +-SLIP*f0,
# widened by one spectral bin (the Hann main-lobe half width is 2 bins of 1/T).
SLIP = 0.02
# Local noise floor: median over +-FLOOR_REL*f0 around the line (excluding the line's own window).
# 25 % is wide enough to hold >30 bins at 200 rpm and narrow enough that the 1/f-like slope of the
# envelope spectrum changes little across it.
FLOOR_REL = 0.25
FLOOR_MIN_HZ = 4.0              # at least +-16 bins of 0.25 Hz for a stable median at very low speed
NFLOOR = 32                     # number of floor bins sampled on each side
# Shaft-order guard: lines at integer multiples of the axle speed come from wheel flats/out-of-round,
# unbalance and misalignment; bins within +-max(1 bin, 0.3 % of k*fr) of k*fr are not counted as bearing
# evidence (unless that would empty the slot).
SHAFT_GUARD_REL = 0.003

# Decision threshold in "x local median" units. For a noise-only envelope spectrum each bin magnitude is
# ~Rayleigh, so P(bin > k*median) = 2^(-k^2). A slot takes the max of ~10 bins: P(slot > 4) ~ 10*2^-16
# ~ 1.5e-4, and a class score is the mean of 2-4 slots, so the false-alarm probability per class and band
# is << 1e-3. A real localised defect gives a harmonic series of lines tens of medians high.
TAU = 4.0
CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """(class -> [(order, weight)]). Orders come from the bearing geometry via fault_orders()."""
    o = fault_orders()
    return {
        # Inner race rotates through the load zone: BPFI harmonics with +-1x sidebands (amplitude modulation).
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # Rolling element hits both races per spin: 2*BSF dominant, BSF weaker (only one race in load zone).
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # Outer race is fixed in the load zone: an unmodulated periodic impact train -> a flat series of
        # BPFO harmonics, equally weighted. 3*BPFO is NOT used: 3*BPFO - (2*BPFI + 1) = NB/2*(1 - 5r) - 1,
        # which is ~0 for this geometry (and many others), so it would collide with an IR sideband.
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


def quad_filters(lo, hi, n=TAPS):
    """Quadrature pair: Hamming-windowed low-pass prototype of half-bandwidth (hi-lo)/2, modulated to the
    band centre by cos and sin. |I + jQ| is the band's analytic-signal envelope."""
    t = np.arange(n) - (n - 1) / 2
    fc, bw2 = (lo + hi) / 2, (hi - lo) / 2
    lp = 2 * bw2 / FS * np.sinc(2 * bw2 / FS * t) * np.hamming(n)
    hi_ = 2 * lp * np.cos(2 * np.pi * fc / FS * t)
    hq = 2 * lp * np.sin(2 * np.pi * fc / FS * t)
    g = np.sqrt((hi_ ** 2).sum())            # unit energy (irrelevant to the ratio, kept for scale)
    return hi_ / g, hq / g


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        self.K = K
        fr = rpm / 60.0
        # 1) quadrature filter bank: channel 2k = in-phase, 2k+1 = quadrature
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            hI, hQ = quad_filters(lo, hi)
            w[2 * k, 0] = hI[::-1]                # torch conv1d is a correlation
            w[2 * k + 1, 0] = hQ[::-1]
        # 2) sum of squares of each pair (1x1 conv on squared outputs) -> |analytic|^2
        self.pairsum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation of the envelope
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        df = FENV / L                              # spectral bin (Hz), = 1/T ~ 0.25 Hz
        nbin = L // 2 + 1
        freqs = np.arange(nbin) * df

        # 4) slots: for each (class, harmonic) the bins of its slip window, and floor bins around it
        tpl = templates()
        slot_idx, floor_idx, harm_w = [], [], []
        for c in ["IR", "B", "OR"]:
            hw = []
            for order, wt in tpl[c]:
                f0 = order * fr
                tol = SLIP * f0 + df
                idx = np.where(np.abs(freqs - f0) <= tol)[0]
                if len(idx) == 0:
                    idx = np.array([int(round(f0 / df))])
                # shaft-order guard
                kk = np.round(freqs[idx] / fr)
                near = (kk >= 1) & (np.abs(freqs[idx] - kk * fr) <= np.maximum(df, SHAFT_GUARD_REL * kk * fr))
                keep = idx[~near]
                if len(keep) == 0:                 # fault line itself sits on a shaft order: keep nearest bin
                    keep = np.array([idx[np.argmin(np.abs(freqs[idx] - f0))]])
                slot_idx.append(keep)
                W = max(FLOOR_REL * f0, FLOOR_MIN_HZ, tol + 8 * df)
                left = np.linspace(f0 - W, f0 - tol - df, NFLOOR)
                right = np.linspace(f0 + tol + df, f0 + W, NFLOOR)
                fl = np.round(np.concatenate([left, right]) / df).astype(int)
                floor_idx.append(np.clip(fl, 1, nbin - 1))
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean over harmonics
        S = max(len(s) for s in slot_idx)
        G = np.zeros((len(slot_idx), S), dtype=np.int64)
        for s, idx in enumerate(slot_idx):
            for q in range(S):
                G[s, q] = idx[min(q, len(idx) - 1)]     # pad by repetition (max is unchanged)
        self.register_buffer("gidx", torch.tensor(G))
        self.register_buffer("fidx", torch.tensor(np.stack(floor_idx), dtype=torch.long))
        self.nh = len(slot_idx)
        H = np.zeros((3, self.nh))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(self.nh, 3, bias=False)
        # 5) head: Normal = TAU (constant), fault class c = its score
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.pairsum, a), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        x = x[:, :, :WIN].float()
        y = self.fb(x)                                         # (B, 2K, N)
        e2 = self.pairsum(y * y)                               # |analytic|^2
        e = torch.sqrt(e2.clamp_min(0.0) + 1e-30)              # envelope (1e-30: only avoids sqrt'(0))
        e = self.pool(e)                                       # (B, K, L)
        e = (e - e.mean(-1, keepdim=True)) * self.hann         # remove DC, Hann window
        spec = torch.fft.rfft(e.double(), dim=-1).abs().float()  # envelope spectrum (B, K, nbin)
        B, K, _ = spec.shape
        nh, S = self.gidx.shape
        line = spec[:, :, self.gidx.reshape(-1)].reshape(B, K, nh, S).max(-1).values
        floor = spec[:, :, self.fidx.reshape(-1)].reshape(B, K, nh, -1).median(-1).values
        ratio = line / (floor + 1e-12 * spec.mean(-1, keepdim=True) + 1e-30)  # relative eps: scale-free
        sc = self.harm(ratio)                                  # (B, K, 3) weighted mean over harmonics
        return sc.max(dim=1).values, sc                        # best band

    def forward(self, x):
        sc, _ = self.scores(x)
        return self.head(sc)
