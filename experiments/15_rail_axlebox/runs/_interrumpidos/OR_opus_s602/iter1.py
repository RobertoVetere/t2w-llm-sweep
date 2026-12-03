"""Iteration 1 of the axlebox bearing network (written by reasoning, no fitting).

Pipeline for one 4 s window (48 kHz, 192000 samples), all weights from formulas:
  Conv1d band-pass bank (K bands) -> |.| (rectification) -> AvgPool smoothing + AvgPool decimation (envelope)
  -> remove mean, Hann window, |rFFT| over the WHOLE 4 s window (0.25 Hz resolution)
  -> divide by a running median over +-1 shaft order (scale-free, robust noise floor)
  -> r^2 = surprise in bits under a Gaussian-noise null (Rayleigh magnitude: P(A > r*median) = 2^(-r^2))
  -> per (class, harmonic): max over a slip-aware search window, minus log2(#bins searched)
  -> per class: weighted mean over harmonics -> max over bands
  -> logits: Normal = constant threshold in bits, faults = class scores (both through log2(1+.))

Main changes against v1 (see REASONING_iter1.md):
  * v1 normalised with LayerNorm(eps=1e-5) on spectra of order 1e-4: eps dominated the variance, so the z-scores
    depended on sensor gain and collapsed (OR z ~0.5 on a clear fault).  Here every step is scale-invariant.
  * v1 analysed 0.5 s chunks (2 Hz resolution); at 200-500 rpm a shaft order is 3-8 Hz, so peaks, sidebands and
    shaft harmonics were not separable.  Here the whole 4 s window is analysed coherently.
  * Search windows follow roller slip (fault lines appear 0-2 % BELOW the kinematic value) and exclude integer shaft
    harmonics (wheel out-of-roundness / unbalance are common on railway wheelsets) and bins claimed by another class.
  * Envelope rate and grid follow the speed (200-2000 rpm) instead of a fixed 5-600 Hz grid.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from t2w_base import fault_orders, FS

WIN_DEPLOY = 192000
CLASSES = ["Normal", "IR", "B", "OR"]

# Band-pass bank. Railway axleboxes are heavy (housing + wheelset) and at a few hundred rpm the impacts are slow, so
# the structural resonances excited by a defect lie lower than in an 1800 rpm motor: the bank starts at 500 Hz.
# Bands overlap by about half so that a resonance is never split between two bands.
BANDS = [(500, 2000), (1000, 3000), (2000, 5000), (3000, 6000),
         (5000, 9000), (6000, 10000), (9000, 14000), (14000, 20000)]
# FIR length: a Hamming-windowed sinc has a transition width ~3.3*FS/N; we want it <= half the lowest band edge
# (250 Hz) so that the 500 Hz edge really rejects the strong low-frequency running vibration of the wheelset.
TAPS = 2 * int(math.ceil(3.3 * FS / (BANDS[0][0] / 2) / 2)) + 1          # = 635 taps
# Envelope decimation: 48 kHz / 16 = 3 kHz envelope rate (Nyquist 1500 Hz). A first AvgPool of the same length
# (stride 1) followed by the decimating one gives a triangular anti-alias kernel (sidelobes -26 dB instead of -13).
POOL = 16
FENV = FS / POOL

# Roller slip: rolling elements and cage lag the kinematic speed, so measured defect lines sit up to ~1-2 % BELOW the
# kinematic value; they cannot be faster. Search window [f0*(1-SLIP_LO), f0*(1+SLIP_HI)], SLIP_HI covering only the
# speed-measurement error (0.5 %). Widened by one FFT bin on each side for the Hann main lobe / bin quantisation.
SLIP_LO, SLIP_HI = 0.02, 0.005
# Shaft harmonics k*fr are excluded (+- this relative tolerance + 1 bin): wheel out-of-roundness, flats and unbalance
# put energy there on healthy axles, and a fault line is never exactly synchronous with the axle.
SHAFT_TOL = 0.003
# Running median half-width in shaft orders: +-1 order holds many bins at any speed (13-130 per side at 200-2000 rpm)
# and still follows the slope of the envelope spectrum; the median ignores the few peaks inside it.
MED_HALF_ORDERS = 1.0
# Decision threshold in bits of surprise (-log2 p-value) of the harmonic-averaged evidence. Under a Gaussian null each
# harmonic excess (after the multiple-search correction) exceeds b bits with probability ~2^-b; requiring a mean of
# 10 bits over >=2-3 harmonics means p ~ 2^-20..2^-30 per class, i.e. < 1e-4 even after the 8 bands x 3 classes
# tested (log2(24) = 4.6 bits). Margin is kept because railway track impacts make the noise heavier than Gaussian.
TAU_BITS = 10.0


def templates():
    """(class, [(multiple of shaft speed, weight)]). Physics of each signature:
    OR: outer race fixed in the load zone -> unmodulated impulse train at BPFO with many harmonics (equal weights).
    IR: inner race turns with the axle through the load zone -> BPFI and 2xBPFI plus 1x-shaft sidebands (half weight).
    B : a roller hits both races once per spin -> 2xBSF and 4xBSF dominant, BSF itself weaker (half weight)."""
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 1.0)],
    }


def bandpass(lo, hi, n=TAPS):
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())        # unit energy: bands comparable (irrelevant after median normalisation)


class Net(nn.Module):
    def __init__(self, rpm, n=WIN_DEPLOY):
        super().__init__()
        fr = rpm / 60.0
        self.fr = fr
        K = len(BANDS)
        self.K = K
        # 1) band-pass bank (torch conv1d is a correlation -> reversed taps; symmetric anyway)
        self.fb = nn.Conv1d(1, K, TAPS, bias=False)
        w = np.stack([bandpass(lo, hi)[::-1] for lo, hi in BANDS])[:, None, :]
        # 2) envelope: |y| then triangular low-pass (two boxcars) and decimation by POOL
        self.smooth = nn.AvgPool1d(POOL, 1)
        self.decim = nn.AvgPool1d(POOL, POOL)
        L = ((n - TAPS + 1) - POOL + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        df = FENV / L                                         # FFT bin width (Hz), 0.25 Hz for 4 s
        self.df = df
        nf = L // 2 + 1
        freqs = np.arange(nf) * df
        # 3) running-median half width in bins (from shaft speed)
        self.mh = max(4, int(round(MED_HALF_ORDERS * fr / df)))
        # 4) search windows -> one-hot gather matrix; ambiguous bins removed
        tpl = templates()
        fmax = max(m for c in tpl for m, _ in tpl[c]) * fr * (1 + SLIP_HI) + df
        assert fmax + self.mh * df < FENV / 2, "envelope rate too low for this speed/geometry: reduce POOL"

        def window(mult):
            f0 = mult * fr
            return (freqs >= f0 * (1 - SLIP_LO) - df) & (freqs <= f0 * (1 + SLIP_HI) + df)

        # bins near integer shaft harmonics (non-bearing, synchronous sources)
        shaft = np.zeros(nf, bool)
        for k in range(1, int(freqs[-1] / fr) + 2):
            shaft |= np.abs(freqs - k * fr) <= SHAFT_TOL * k * fr + df
        # bins claimed by more than one class -> evidence for neither
        owner = np.zeros((3, nf), bool)
        for c, name in enumerate(["IR", "B", "OR"]):
            for mult, _ in tpl[name]:
                owner[c] |= window(mult)
        shared = owner.sum(0) > 1
        slots, harm_w, nbins = [], [], []
        for c, name in enumerate(["IR", "B", "OR"]):
            hw = []
            for mult, wt in tpl[name]:
                idx = np.where(window(mult) & ~shaft & ~shared)[0]
                if len(idx) == 0:                             # harmonic fully masked: drop it (weight 0)
                    idx = np.where(window(mult))[0][:1]
                    wt = 0.0
                slots.append(idx); hw.append(wt); nbins.append(len(idx))
            hw = np.array(hw)
            harm_w.append(hw / hw.sum())
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, nf))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0     # pad by repeating (max unaffected)
        self.gather = nn.Linear(nf, len(slots) * S, bias=False)
        # multiple-comparison correction: the max of N independent Rayleigh bins gains log2(N) bits by chance.
        # Hann makes neighbouring bins correlated (~2 bins per independent cell) -> N = nbins/2, at least 1.
        corr = np.log2(np.maximum(np.array(nbins) / 2.0, 1.0))
        self.register_buffer("corr", torch.tensor(corr, dtype=torch.float32))
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w.copy(), dtype=torch.float32))
            self.gather.weight.copy_(torch.tensor(G, dtype=torch.float32))
            self.harm.weight.copy_(torch.tensor(H, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)
        self.slots = slots

    def spectrum_bits(self, x):
        """Envelope spectrum in bits of surprise, shape (B, K, nf)."""
        y = self.fb(x)                                        # (B, K, N-TAPS+1)
        e = self.decim(self.smooth(torch.abs(y)))             # envelope (B, K, L)
        e = e[..., :self.L]
        e = e - e.mean(-1, keepdim=True)                      # no DC
        E = torch.fft.rfft(e * self.hann, dim=-1).abs()       # (B, K, nf)
        B, K, nf = E.shape
        pad = Fn.pad(E.reshape(B * K, 1, nf), (self.mh, self.mh), mode="reflect")
        med = pad.unfold(-1, 2 * self.mh + 1, 1).median(-1).values.reshape(B, K, nf)
        # relative floor only guards against an all-zero input; it keeps the network gain-independent
        med = med + 1e-9 * med.mean(-1, keepdim=True) + 1e-30
        r = E / med
        # Rayleigh null: P(A > r * median) = 2^(-r^2) -> r^2 is -log2 p, the surprise in bits
        return r * r

    def forward(self, x, return_scores=False):
        bits = self.spectrum_bits(x)
        B, K, nf = bits.shape
        g = self.gather(bits).view(B, K, self.nh, self.S).max(-1).values   # best bin of each search window
        g = torch.relu(g - self.corr)                         # excess over chance; negative evidence clipped at 0
        sc = self.harm(g).max(dim=1).values                   # (B, 3): harmonic-weighted mean, best band
        out = torch.cat([torch.full((B, 1), TAU_BITS, dtype=sc.dtype, device=sc.device), sc], 1)
        out = torch.log2(1.0 + out)                           # compress bits into a readable logit scale
        return (out, sc) if return_scores else out
