"""Bearing network iter1 for railway axleboxes (4 s windows at 48 kHz, low axle speed).

Pipeline (all weights fixed by formulas, nothing learned):
  1) band-pass bank in the frequency domain (raised-cosine band masks) + analytic signal  -> envelope per band
     (this is the exact Hilbert envelope, replacing v1's |FIR| + AvgPool approximation)
  2) envelope spectrum over the WHOLE 4 s window (Hann window, DFT magnitude) -> resolution 0.25 Hz
  3) for every fault harmonic: peak inside a tolerance window / median of the local background
     (a ratio, so it is independent of the accelerometer gain; v1's LayerNorm eps=1e-5 crushed the z-scores
     of signals whose envelope spectrum is ~1e-5)
  4) class score = weighted geometric mean of the harmonic ratios, divided by a Rayleigh false-alarm threshold;
     best band wins (max over bands); Normal logit = 0 (the decision boundary).
Every fault frequency comes from t2w_base.fault_orders(); speed enters only through fr = rpm / 60.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders

FS = 48000                       # accelerometer sampling rate (Hz)
NWIN = 192000                    # 4 s deployed window
DF = FS / NWIN                   # envelope-spectrum bin width (Hz) = 1 / T = 0.25 Hz

# Carrier bands: octaves from 500 Hz to 16 kHz plus the same octaves shifted by half an octave, so that any
# structural resonance excited by the impacts falls well inside at least one band. 500 Hz is the lowest edge:
# at low axle speed the impact energy is small and mostly excites the lower housing modes (1-6 kHz in the
# axlebox), which v1 (bands from 1 kHz, tuned for a motor at 1800 rpm) under-used. 16 kHz stays below the
# usual mounted-accelerometer resonance and below the 0.4*FS anti-alias region.
OCT_LO = [500.0 * 2 ** (k / 2) for k in range(10)]           # 500, 707, 1000, ... , 11314 Hz
BANDS_ALL = [(lo, 2 * lo) for lo in OCT_LO if 2 * lo <= 16000.0 + 1e-6]
EDGE = 0.1                       # raised-cosine edge = 10 % of the band edge frequency (smooth mask, little ringing)

P_FA = 1e-3                      # accepted false-alarm probability per class and window (about 1 in 1000 windows)
SLIP = 0.01                      # rolling-element slip / speed-reading error: fault lines move by up to ~1 %
CLASSES = ["Normal", "IR", "B", "OR"]


def templates(o):
    """(class, [(order, weight)]) - same physics as v1:
    IR: BPFI, 3xBPFI and the 1x sidebands from load-zone amplitude modulation (inner ring rotates with the axle).
    B : 2xBSF (a roller defect hits both races per spin), 4xBSF, and BSF itself (weaker, one race contact).
    OR: BPFO and 2xBPFO (stationary defect in the load zone -> clean impulse comb, harmonics of similar size).
    Weights 1 for the main lines, 0.5 for lines expected weaker (sidebands, BSF fundamental)."""
    return {
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


def tol_hz(f0):
    # tolerance = slip (1 %) + 1.5 bins (Hann main lobe half-width is 2 bins; 1.5 keeps the peak while staying narrow)
    return SLIP * f0 + 1.5 * DF


def band_mask(lo, hi, freqs):
    """Raised-cosine band-pass mask (1 in [lo, hi], cosine roll-off of width EDGE*edge outside)."""
    m = np.zeros_like(freqs)
    wl, wh = EDGE * lo, EDGE * hi
    m[(freqs >= lo) & (freqs <= hi)] = 1.0
    a = (freqs > lo - wl) & (freqs < lo)
    m[a] = 0.5 * (1 - np.cos(np.pi * (freqs[a] - (lo - wl)) / wl))
    b = (freqs > hi) & (freqs < hi + wh)
    m[b] = 0.5 * (1 + np.cos(np.pi * (freqs[b] - hi) / wh))
    return m


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        o = fault_orders()
        tpl = templates(o)
        # all candidate lines (orders), used to detect coincidences between classes
        all_lines = [(c, mult) for c in ["IR", "B", "OR"] for mult, _ in tpl[c]]

        # --- harmonic selection: drop a line that cannot be told apart from another physical source --------------
        # A line within (tolerance of both + 2 bins) of an integer shaft order (unbalance, wheel out-of-round,
        # coupling: present in every healthy axle, see 3x in cases 1/4) or of a line of ANOTHER class is
        # ambiguous; it is removed from the template. Fundamentals of a class are never removed (otherwise
        # the class would be blind); if they coincide, the class still uses them. This keeps the network valid
        # when the geometry changes (e.g. for a 6205 ball bearing 3xBPFO ~ 2xBPFI).
        self.lines = []                                   # (class index, f0 Hz, weight)
        cls_w = {c: [] for c in ["IR", "B", "OR"]}
        for c in ["IR", "B", "OR"]:
            for i, (mult, wt) in enumerate(tpl[c]):
                f0 = mult * fr
                guard = tol_hz(f0) + 2 * DF
                near_shaft = abs(mult - round(mult)) * fr < guard and round(mult) >= 1
                near_other = any(c2 != c and abs(m2 - mult) * fr < guard + tol_hz(m2 * fr) for c2, m2 in all_lines)
                is_fund = (i == 0)
                if (near_shaft or near_other) and not is_fund:
                    continue
                cls_w[c].append((f0, wt))
        for ci, c in enumerate(["IR", "B", "OR"]):
            s = sum(wt for _, wt in cls_w[c])
            for f0, wt in cls_w[c]:
                self.lines.append((ci, f0, wt / s))       # weights normalised: score = weighted geometric mean

        fmax_env = max(f0 + tol_hz(f0) for _, f0, _ in self.lines)
        # --- carrier bands valid at this speed ---------------------------------------------------------------
        # Demodulation needs the band to hold the carrier plus the sidebands at +-f_env: bandwidth >= 2*fmax_env,
        # and the lower edge above 2*fmax_env so the fault line itself (direct vibration) is not inside the band.
        self.bands = [(lo, hi) for lo, hi in BANDS_ALL if hi - lo >= 2 * fmax_env and lo >= 2 * fmax_env]
        K = len(self.bands)
        self.K = K
        freqs = np.fft.rfftfreq(NWIN, 1 / FS)
        M = np.stack([band_mask(lo, hi, freqs) for lo, hi in self.bands])        # (K, N/2+1)
        # factor 2 on the positive frequencies -> analytic signal whose modulus is the envelope
        self.register_buffer("mask", torch.tensor(2.0 * M, dtype=torch.float32).unsqueeze(0))
        self.register_buffer("hann", torch.tensor(np.hanning(NWIN), dtype=torch.float32))

        # --- per line: peak bins and background bins ---------------------------------------------------------
        nbin = int(math.ceil(fmax_env * 1.6 / DF)) + 4
        self.nbin = nbin
        fb = np.arange(nbin) * DF
        self.peak_idx, self.bg_idx = [], []
        logthr, cls, wts = [], [], []
        for ci, f0, wt in self.lines:
            t = tol_hz(f0)
            pk = np.where(np.abs(fb - f0) <= t)[0]
            # background: constant-Q neighbourhood +-30 % of f0 (envelope spectra have a 1/f-like floor, so the
            # reference must scale with frequency), at least 40 bins wide each side for a stable median, minus a
            # guard of 2 bins around the tolerance window (Hann leakage of the peak itself).
            W = max(0.3 * f0, t + 40 * DF)
            d = np.abs(fb - f0)
            bg = np.where((d > t + 2 * DF) & (d <= W) & (fb >= 0.5))[0]   # skip the DC / sub-0.5 Hz drift
            self.register_buffer(f"pk{len(self.peak_idx)}", torch.tensor(pk, dtype=torch.long))
            self.register_buffer(f"bg{len(self.bg_idx)}", torch.tensor(bg, dtype=torch.long))
            self.peak_idx.append(len(self.peak_idx))
            self.bg_idx.append(len(self.bg_idx))
            # Rayleigh threshold: in a bin with only noise the envelope-spectrum magnitude is Rayleigh(sigma),
            # median = sigma*sqrt(2 ln2). P(max of n bins > a*sigma) ~ n*exp(-a^2/2). With n = (peak bins) x (bands,
            # because the best band is kept) and P = P_FA: a = sqrt(2 ln(n/P_FA)); ratio threshold = a/sqrt(2 ln 2).
            n = len(pk) * K
            a = math.sqrt(2 * math.log(n / P_FA))
            logthr.append(math.log(a / math.sqrt(2 * math.log(2))))
            cls.append(ci)
            wts.append(wt)
        L = len(self.lines)
        # class aggregation matrix: score_c = sum_h w_h * (log r_h - log thr_h)  (weighted geometric mean of r/thr)
        A = np.zeros((3, L))
        for h in range(L):
            A[cls[h], h] = wts[h]
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        self.register_buffer("logthr", torch.tensor(logthr, dtype=torch.float32))

    def envelope_spectrum(self, x):
        X = torch.fft.rfft(x.double(), dim=-1)                             # (B,1,N/2+1)
        N = x.shape[-1]
        Z = torch.zeros(x.shape[0], self.K, N, dtype=torch.complex128, device=x.device)
        Z[..., : N // 2 + 1] = X * self.mask.double()                     # analytic band signal (pos. freqs only)
        env = torch.fft.ifft(Z, dim=-1).abs()                              # (B,K,N) Hilbert envelope
        env = env - env.mean(-1, keepdim=True)                             # remove DC (mean impact energy)
        S = torch.fft.rfft(env * self.hann.double(), dim=-1).abs()        # envelope spectrum
        return S[..., : self.nbin]

    def forward(self, x, return_scores=False):
        S = self.envelope_spectrum(x)                                      # (B,K,nbin)
        logr = []
        for h in range(len(self.lines)):
            pk = getattr(self, f"pk{h}")
            bg = getattr(self, f"bg{h}")
            peak = S[..., pk].max(-1).values
            base = S[..., bg].median(-1).values.clamp_min(1e-300)          # only guards an all-zero input
            # ratios < 1 carry no evidence of absence (a harmonic can vanish in noise), so log r is floored at 0
            logr.append(torch.log(peak / base).clamp_min(0.0))
        logr = torch.stack(logr, -1).float()                               # (B,K,L)
        sc = (logr - self.logthr) @ self.A.T                               # (B,K,3)
        sc = sc.max(dim=1).values                                          # best carrier band
        out = torch.cat([torch.zeros_like(sc[:, :1]), sc], dim=1)         # Normal logit = 0 = threshold
        return (out, logr) if return_scores else out
