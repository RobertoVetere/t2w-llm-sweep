"""Axlebox bearing network, iteration 1 (written by reasoning, no fitting).

Input  x: (B, 1, N) with N = 192000 (4 s at 48 kHz); output logits (B, 4) = [Normal, IR, B, OR].

Pipeline (all weights from formulas / physics, see comments):
  0. RMS normalisation of the window           -> the diagnosis depends on periodicity, not on absolute level
  1. Conv1d band-pass filter bank (5 bands)   -> isolates structural resonances excited by the impacts
  2. |.| + AvgPool1d                            -> envelope (demodulation), decimated to 3000 Hz
  3. Hann window + |rFFT| over the WHOLE 4 s   -> envelope spectrum with 0.25 Hz resolution
  4. local moving median                        -> noise floor; line evidence = log(peak / floor)
  5. comb of fault lines per class (orders from t2w_base.fault_orders()), tolerance windows, max-pool
  6. weighted mean of clipped line evidence per class, max over bands -> fault logits; Normal = constant TAU
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from t2w_base import fault_orders, bandpass, FS, TAPS

# Resonance bands (Hz). Same physical argument as v1: impacts excite housing resonances in the kHz range,
# far above the shaft/gear/wheel-rail low-frequency content. Kept identical to v1 so the B/OR behaviour is preserved.
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
POOL = 16                    # envelope rate FS/POOL = 3000 Hz -> Nyquist 1500 Hz covers 3*BPFI up to 2000 rpm
FENV = FS / POOL             #   (BPFI <= ~0.6*NB*fr; NB=20, fr=33 Hz -> 3*BPFI ~ 1200 Hz < 1500 Hz)
MED_HZ = 10.0                # width of the moving-median noise-floor window (Hz): wide enough (>= 40 bins at
                             #   0.25 Hz) that a few fault lines inside it cannot move the median, narrow enough to
                             #   follow the 1/f tilt of envelope spectra.
SLIP = 0.02                  # tolerance on every line: rolling-element slip (1-2 %) + speed-tag error (~1 %,
                             #   seen as the shaft line at 0.99x in report_v1) -> +-2 % of the line frequency
CAP = math.log(10.0)         # one line may contribute at most a factor 10 over the floor (20 dB): a single
                             #   strong spurious line (e.g. a shaft harmonic) cannot alone raise a class score
TAU = math.log(10 ** 0.5)    # Normal logit: a class needs its lines on average >= sqrt(10) (10 dB) over the
                             #   floor. For pure noise the envelope magnitude is Rayleigh; max of ~10 bins over
                             #   the median is ~2 (log ~0.7), and P(single bin > 3.16 x median) ~ 1e-3.
W_AMBIG = 0.25               # weight of a line that coincides (within tolerance) with a line of another fault
                             #   family: ambiguous evidence counts 1/4 of an unambiguous line


def class_combs(fr):
    """Lines (Hz) and weights per class. All orders from fault_orders()."""
    o = fault_orders()
    fi, fo, fb, ft = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    # IR: the defect rotates with the shaft through the load zone -> BPFI harmonics amplitude-modulated at 1x
    #     -> sidebands k*BPFI +- 1x (seen up to +-3x in case 0; +-1, +-2 used, they are the strongest)
    ir = [(fi, 1.0), (2 * fi, 1.0), (3 * fi, 0.5),
          (fi - 1, 1.0), (fi + 1, 1.0), (fi - 2, 0.5), (fi + 2, 0.5),
          (2 * fi - 1, 0.5), (2 * fi + 1, 0.5)]
    # B: a damaged roller hits both races once per spin -> 2*BSF and its harmonics; modulated by the cage
    #    (FTF) as it travels through the load zone -> 2*BSF +- FTF; the BSF line itself appears weaker.
    b = [(2 * fb, 1.0), (4 * fb, 1.0), (6 * fb, 0.5), (fb, 0.5),
         (2 * fb - ft, 0.5), (2 * fb + ft, 0.5)]
    # OR: fixed defect in the fixed load zone -> clean BPFO harmonics, no modulation
    orc = [(fo, 1.0), (2 * fo, 1.0), (3 * fo, 0.5), (4 * fo, 0.5)]
    # extended families used only to detect coincidences (which lines each fault may also produce)
    ext = {
        "IR": [k * fi + m for k in (1, 2, 3) for m in range(-3, 4)],
        "B": [fb] + [2 * k * fb + s * ft for k in range(1, 5) for s in (-1, 0, 1)],
        "OR": [k * fo for k in range(1, 6)],
    }
    out = {}
    for c, comb in (("IR", ir), ("B", b), ("OR", orc)):
        lines = []
        for order, w in comb:
            amb = any(abs(e - order) < SLIP * (e + order) for d, E in ext.items() if d != c for e in E)
            lines.append((order * fr, w * (W_AMBIG if amb else 1.0)))
        out[c] = lines
    return out


class Net(nn.Module):
    def __init__(self, rpm, n_samples=192000):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) FIR band-pass bank (Hamming-windowed sinc, unit energy), as in v1
        self.fb = nn.Conv1d(1, K, TAPS, bias=False)
        w = np.zeros((K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            w[k, 0] = bandpass(lo, hi)[::-1]
        # 2) envelope: |y| then moving average of POOL samples (low-pass ~FENV/2) and decimation
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (n_samples - TAPS + 1) // POOL
        self.L = L
        self.df = FENV / L                                   # envelope-spectrum bin width (0.25 Hz for 4 s)
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        nb = L // 2 + 1
        self.med_w = int(round(MED_HZ / self.df)) | 1        # odd number of bins
        # 3) line selection: for every line, all bins within +-(SLIP*f + 1 bin); slot max = peak picking
        combs = class_combs(fr)
        slots, wts, cls, nbias = [], [], [], []
        for ci, c in enumerate(["IR", "B", "OR"]):
            for f0, wt in combs[c]:
                if f0 <= 0 or f0 >= FENV / 2 - SLIP * f0:   # line outside the envelope band: unusable
                    continue
                tol = SLIP * f0 + self.df                    # +1 bin for the FFT grid quantisation
                lo = max(1, int(math.ceil((f0 - tol) / self.df)))
                hi = min(nb - 1, int(math.floor((f0 + tol) / self.df)))
                slots.append(list(range(lo, hi + 1)))
                # expected noise peak: for pure noise |FFT| is Rayleigh; the median of the max of n independent
                # bins, relative to the Rayleigh median, is sqrt(-ln(1 - 0.5**(1/n)) / ln 2). Hann-windowed bins
                # are correlated over ~2 bins (ENBW 1.5 bins) -> n = number of bins / 2. Subtracting its log makes
                # a noise-only line score ~0 whatever the window width (low vs high harmonics, low vs high rpm).
                n_ind = max(1.0, (hi - lo + 1) / 2.0)
                nbias.append(0.5 * math.log(-math.log(1 - 0.5 ** (1 / n_ind)) / math.log(2)))
                wts.append(wt)
                cls.append(ci)
        S = max(len(s) for s in slots)
        idx = np.array([[s[min(q, len(s) - 1)] for q in range(S)] for s in slots])   # pad by repetition
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))
        self.register_buffer("nbias", torch.tensor(nbias, dtype=torch.float32))
        # 4) per-class weighted mean of line evidence (weights normalised per class)
        H = np.zeros((3, len(slots)))
        for j, (ci, wt) in enumerate(zip(cls, wts)):
            H[ci, j] = wt
        H /= H.sum(1, keepdims=True)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 5) head: Normal = TAU constant; fault c = its score
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4); bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.harm.weight.copy_(torch.tensor(H, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        x = x - x.mean(-1, keepdim=True)
        # 0) scale invariance: v1 failed because its LayerNorm eps (1e-5) swamped the variance of an
        #    envelope spectrum of a 0.01 g signal; normalising by the RMS removes the dependence on level.
        x = x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-12)
        e = self.pool(self.fb(x).abs())                                  # (B, K, L)
        e = e[..., : self.L]
        e = e - e.mean(-1, keepdim=True)                                 # remove DC of the envelope
        A = torch.fft.rfft(e * self.hann, dim=-1).abs()                  # (B, K, nb)
        h = self.med_w // 2
        Ap = Fn.pad(A, (h, h), mode="replicate")
        floor = Ap.unfold(-1, self.med_w, 1).median(-1).values            # moving median noise floor
        ev = torch.log(A / (floor + 1e-12) + 1e-12)                       # line evidence (log ratio)
        g = ev[..., self.idx].max(-1).values                              # (B, K, nslots) peak in window
        g = (g.clamp(max=CAP) - self.nbias).clamp(min=0.0)            # evidence above the expected noise peak
        sc = self.harm(g)                                                 # (B, K, 3)
        return sc.max(dim=1).values, sc                                   # best band

    def forward(self, x):
        sc, _ = self.scores(x)
        return self.head(sc)
