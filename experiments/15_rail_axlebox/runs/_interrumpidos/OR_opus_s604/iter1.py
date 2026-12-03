"""Bearing network, iteration 1 (railway axlebox, 4 s windows at 48 kHz).

Same physics as v1 (band-pass -> rectification -> low-pass = envelope -> envelope spectrum -> look for the
fault frequencies of fault_orders()), with four changes motivated by the outer-race miss (case 0, see
REASONING_iter1.md):

  1. The envelope spectrum is computed on the whole 4 s window (0.25 Hz resolution, zero-padded to 0.125 Hz
     bins) instead of on eight 0.5 s chunks (2 Hz resolution).  At axle speeds of 200-500 rpm the fault lines are
     only a few Hz apart from shaft harmonics and from each other, so 2 Hz bins smear them into the floor.
  2. The spectrum is normalised LOCALLY by a median (peak / median of the bins within +-1 shaft order) instead of
     a global z-score over 5-600 Hz.  The envelope spectrum of a railway axlebox is not flat (low-frequency
     wheel/rail content, impulsive shocks), so the global standard deviation was inflated and the very clear
     BPFO line of case 0 only reached z ~ 0.5.  The median is robust to the impulsive shocks seen in the
     healthy windows (kurtosis up to 68).
  3. A low band (600-2000 Hz) is added: the heavy axlebox housing transmits the bearing impacts mainly through
     its low structural resonances (case 0 is 15-35x the floor below 5 kHz, invisible above 10 kHz).  A band is
     only used if it is wide enough to carry the modulation (bandwidth >= 2 x the highest envelope line
     examined), so at high rpm the narrow low band switches itself off.
  4. Each class is a harmonic COMB with a common slip factor: the harmonics of a real fault are exact multiples
     of the true fault frequency, which differs from the kinematic one by roller slip and speed-sensor error.
     The score is the geometric mean of the normalised peaks of the comb terms, so one strong unrelated line
     cannot fake a fault; all terms must be present together.

Only standard PyTorch ops; nothing is fitted.  Every number has a physical justification next to it.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders

FS = 48000                      # sampling rate of the axlebox accelerometer (Hz)
WIN = 192000                    # 4 s window
TAPS = 1023                     # FIR length: Hamming transition width ~3.3*FS/TAPS = 155 Hz, narrow enough
                                # for the 600 Hz lower edge of the lowest band
POOL = 16                       # envelope rate FS/16 = 3000 Hz -> Nyquist 1500 Hz, above the highest line
                                # examined at 2000 rpm (3*BPFI + 1x ~ 0.95 kHz for the axlebox bearing)
FENV = FS / POOL
NFFT_PAD = 2                    # zero-pad the envelope 2x: 0.125 Hz bins, limits scalloping loss to < 1 dB
# Demodulation bands (Hz).  Lowest band starts at 600 Hz, above the wheel/rail and gear-mesh structural
# vibration that dominates the axlebox below a few hundred Hz; the others are the v1 bands (structural
# resonances of the housing at higher frequency for lighter housings / smaller bearings).
BANDS = [(600, 2000), (1000, 3000), (2000, 5000), (5000, 10000), (10000, 16000), (16000, 22000)]
SLIP_LO, SLIP_HI = -0.02, 0.01  # rolling elements/cage lag the kinematic speed by 1-2 % (slip under light load),
                                # plus ~1 % speed-sensor error either way
BG_ORDERS = 1.0                 # local background = median over +-1 shaft order around the line: wide enough
                                # to hold many noise bins, narrow enough to follow the sloping floor
BG_MIN_HZ = 2.5                 # ... but at least +-2.5 Hz (20 bins) at very low speed so the median is stable
# Decision threshold on the geometric mean of normalised peaks.  For a noise-only bin, |X| is Rayleigh and
# P(|X|/median > rho) = 2^(-rho^2).  rho = 3 gives 2^-9 = 0.2 % per bin; requiring the GEOMETRIC MEAN of three
# comb terms (each the max over 3 bins) to exceed 3 is, under noise, far rarer than one-in-a-thousand even after
# the max over slip steps and bands, while a real fault lifts its lines 10-30x above the floor.
TAU = 3.0
CLASSES = ["Normal", "IR", "B", "OR"]


def bandpass(lo, hi, n=TAPS):
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())        # unit energy: same white-noise gain in every band


def class_terms(fr):
    """Comb terms per class: list of (multiple of the class fundamental, sideband offset in Hz or None).
    Fundamental frequencies (Hz) and sideband spacings come only from fault_orders()."""
    o = fault_orders()
    ftf = o["ftf"] * fr
    return {
        # Outer race: fixed defect in the load zone -> unmodulated impulses at BPFO and harmonics.
        "OR": (o["bpfo"] * fr, [(1, None), (2, None), (3, None)]),
        # Inner race: defect rotates with the shaft through the load zone -> lines at k*BPFI, often weaker than
        # their +-1x sidebands (amplitude modulation at shaft speed); a term counts the centre OR the pair.
        "IR": (o["bpfi"] * fr, [(1, fr), (2, fr), (3, fr)]),
        # Rolling element: the defect hits both races once per spin -> 2*BSF dominant with its harmonic 4*BSF;
        # the roller rides with the cage through the load zone -> +-FTF sidebands.  The odd term (BSF, from
        # unequal inner/outer impacts) is the third term.
        "B": (o["bsf"] * fr, [(2, ftf), (4, ftf), (1, ftf)]),
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        self.fr = fr
        terms = class_terms(fr)
        nfft = NFFT_PAD * (WIN // POOL)
        self.nfft = nfft
        df = FENV / nfft
        nbin = nfft // 2 + 1

        # highest envelope frequency any comb can look at: needed for the band-width rule and sanity
        fmax = 0.0
        for c, (f0, tl) in terms.items():
            for h, sb in tl:
                fmax = max(fmax, h * f0 * (1 + SLIP_HI) + (sb or 0.0))
        assert fmax < FENV / 2, "envelope Nyquist too low for this speed"
        # a band carries modulation up to (hi-lo)/2 Hz; keep only bands at least 2*fmax wide
        bands = [(lo, hi) for lo, hi in BANDS if hi - lo >= 2 * fmax]
        K = len(bands)
        self.K = K

        # 1) band-pass filter bank (conv1d is correlation, so the taps are reversed)
        self.fb = nn.Conv1d(1, K, TAPS, bias=False, padding=TAPS // 2)
        w = np.zeros((K, 1, TAPS))
        for k, (lo, hi) in enumerate(bands):
            w[k, 0] = bandpass(lo, hi)[::-1]
        # 2) |.| then average pooling = rectified envelope, low-passed and decimated to FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = WIN // POOL
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))

        # 3) comb indices.  For each class: slip grid such that the highest harmonic moves <= 1 bin per step.
        self.cls = ["IR", "B", "OR"]
        self.comb = []
        for ci, c in enumerate(self.cls):
            f0, tl = terms[c]
            hmax = max(h for h, _ in tl)
            nstep = int(math.ceil((SLIP_HI - SLIP_LO) * hmax * f0 / df)) + 1
            slips = np.linspace(SLIP_LO, SLIP_HI, nstep)
            cen, sbl, sbh, bg = [], [], [], []
            for h, sb in tl:
                fc = h * f0 * (1 + slips)                       # (S,) slipped line positions
                # B sidebands (FTF) slip with the cage; IR sidebands (1x) are the true shaft speed
                sbs = None if sb is None else (sb * (1 + slips) if c == "B" else np.full_like(slips, sb))
                def idx3(f):                                    # nearest bin and its two neighbours: the Hann
                    b = np.rint(f / df).astype(int)             # main lobe is +-4 bins wide at 0.125 Hz/bin
                    return np.clip(np.stack([b - 1, b, b + 1], -1), 1, nbin - 1)
                cen.append(idx3(fc))
                if sbs is None:
                    sbl.append(idx3(fc)); sbh.append(idx3(fc))  # no sidebands: pair == centre (no effect)
                else:
                    sbl.append(idx3(fc - sbs)); sbh.append(idx3(fc + sbs))
                half = max(BG_ORDERS * fr, BG_MIN_HZ)
                fnom = h * f0
                bg.append(np.clip(np.arange(np.rint((fnom - half) / df), np.rint((fnom + half) / df) + 1)
                                  .astype(int), 1, nbin - 1))
            nb = max(len(x) for x in bg)
            bgi = np.stack([np.pad(x, (0, nb - len(x)), mode="edge") for x in bg])   # repeat edge: median ~ same
            for name, arr in [("cen", cen), ("sbl", sbl), ("sbh", sbh)]:
                self.register_buffer(f"{c}_{name}", torch.tensor(np.stack(arr), dtype=torch.long))  # (T,S,3)
            self.register_buffer(f"{c}_bg", torch.tensor(bgi, dtype=torch.long))                   # (T,W)

        # 4) head: fault logits = log of the comb score; Normal = log(TAU) (the threshold)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = math.log(TAU)
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def envelope_spectrum(self, x):
        y = self.fb(x)[..., :WIN]                       # (B,K,N) band-passed
        e = self.pool(y.abs())                          # (B,K,L) envelope
        e = (e - e.mean(-1, keepdim=True)) * self.hann  # remove DC, Hann window (sidelobes -31 dB)
        return torch.fft.rfft(e, n=self.nfft).abs()     # (B,K,nbin)

    def class_score(self, M, c):
        cen, sbl, sbh, bg = (getattr(self, f"{c}_{n}") for n in ["cen", "sbl", "sbh", "bg"])
        T, S, _ = cen.shape
        B, K, _ = M.shape
        def take(ix):                                   # (B,K,T,S) max over the 3 bins
            return M[:, :, ix.reshape(-1)].reshape(B, K, T, S, 3).max(-1).values
        floor = M[:, :, bg.reshape(-1)].reshape(B, K, T, -1).median(-1).values.clamp_min(1e-12)  # (B,K,T)
        rc = take(cen) / floor[..., None]
        rs = torch.sqrt(take(sbl) * take(sbh)) / floor[..., None]   # sideband pair: geometric mean
        r = torch.maximum(rc, rs)                       # a term is present as its centre line or its pair
        logs = torch.log(r.clamp_min(1e-6)).mean(2)     # geometric mean over comb terms -> (B,K,S)
        return logs.amax(dim=(1, 2))                    # best slip and best band (B,)

    def forward(self, x, return_scores=False):          # x: (B,1,192000)
        M = self.envelope_spectrum(x)
        sc = torch.stack([self.class_score(M, c) for c in self.cls], 1)   # (B,3) log comb scores
        out = self.head(sc)
        return (out, sc) if return_scores else out
