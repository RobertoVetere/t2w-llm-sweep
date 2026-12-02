"""iter2: iter1 with a physically correct null for the "residual envelope modulation" ball detector.

What iter1 did: v1 (HandNet) + a detector of envelope modulation that is NOT at shaft
harmonics and NOT at race-fault lines (an irregular rolling-element defect), measured
relative to WHITE Gaussian noise passed through the same band filters.

The flaw (see REASONING_iter2.md): for stationary Gaussian noise the envelope spectrum
of a band-passed signal is not universal - it is (approximately) the autocorrelation of
the signal's own power spectrum inside the band. A band whose power is concentrated in
a narrow structural resonance has an envelope whose fluctuations are concentrated below
~ the resonance bandwidth, so the residual modulation index of perfectly healthy,
perfectly Gaussian vibration changes by a factor 0.3 ... 2 depending only on the
transfer function of the machine housing. A white-noise reference therefore mixes
"spectral colour" (a property of the structure) with "non-stationary modulation" (a
property of a defect). On synthetic healthy machines with one sharp resonance in
1-6 kHz iter1 gives s = 1.5-2.2 > 1.3 and calls them ball faults: it would not transfer.

The fix: the null is the SAME window with its Fourier phases randomised (a surrogate,
standard in non-linearity / cyclostationarity testing). The surrogate has exactly the
signal's power spectrum (same resonances, same tones, same band levels) but is
stationary Gaussian, i.e. carries no impacts and no cyclic modulation. The ratio
mi(x) / mi(surrogate(x)) is 1 for any healthy-like stationary vibration whatever the
housing resonances, and > 1 only when the envelope is modulated by the signal's phase
structure (impacts, intermittent rolling-element contact).

Everything else (v1 logits, line mask, band floor, cap) is inherited from iter1.
All fault frequencies come from t2w_base.fault_orders().
"""
import math
import numpy as np
import torch, torch.nn as nn
from t2w_base import (HandNet, fault_orders, FGRID, NPH, TAU, WIN, FS)

GRID_MAX = float(FGRID[-1])

# Tolerance around each removed (explained) envelope line: 1 % speed slip / geometry
# uncertainty plus the Hann main-lobe half-width 2 / T_window (4 Hz for 0.5 s).
T_WIN = WIN / FS
def _tol(f0):
    return 0.01 * f0 + 2.0 / T_WIN

# A band more than 20 dB below the strongest band carries < 1 % of the vibration power;
# its envelope statistics are dominated by sensor noise, so it does not vote.
BAND_FLOOR = 10 ** (-20 / 20)

# Number of phase-randomised surrogates averaged for the reference. The reference is an
# estimate of the expected Gaussian modulation index; averaging NS independent
# surrogates reduces its relative scatter by sqrt(NS) (~5 % -> 2.5 % for NS = 4), so the
# scatter of the ratio is dominated by the measured window, not by the reference.
NS = 4
PHASE_SEED = 2024      # phases are random numbers, not data

# Residual-modulation threshold, in units of the same-spectrum Gaussian reference.
# Null distribution (stationary Gaussian vibration of ANY colour, with shaft-synchronous
# amplitude modulation): the statistic is a max over up to 3 valid bands of a ratio of
# ~200-bin power averages; its mean is ~1.13 (the max over bands biases it above 1) and
# its spread grows when a band is dominated by one narrow resonance (fewer independent
# envelope bins): std up to ~0.09 (Q = 60 resonance). Threshold = 1.13 + 5 x 0.09 = 1.58,
# a 5-sigma test against the worst-case (narrowest-resonance) Gaussian null, i.e.
# residual envelope power ~2.5x that of a Gaussian process with the same spectrum.
S_TH = 1.13 + 5 * 0.09

# Maximum margin of the ball logit over Normal (TAU): a race template that clears the
# Gaussian-noise ceiling of v1 (~TAU + 0.1 for the 2-harmonic OR template) by a clear
# margin (> TAU + CAP) still wins, so IR / OR decisions of v1 are preserved.
CAP = 0.5

# 1 logit unit per unit of reference modulation (same scale as v1's z-score logits).
BETA = 1.0


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)
        fr = rpm / 60.0
        o = fault_orders()
        F = len(FGRID)
        # --- mask of "explained" envelope bins: shaft harmonics + race-fault lines ---
        lines = []
        k = 1
        while k * fr <= GRID_MAX + 5:
            lines.append(k * fr); k += 1
        for key in ("bpfo", "bpfi"):
            f0 = o[key] * fr
            k = 1
            while k * f0 - fr <= GRID_MAX + 5:
                lines.append(k * f0)
                if key == "bpfi":          # IR defect rotates with the shaft: +-1x sidebands
                    lines += [k * f0 - fr, k * f0 + fr]
                k += 1
        explained = np.zeros(F, dtype=bool)
        for f0 in lines:
            explained |= np.abs(FGRID - f0) <= _tol(f0)
        resid = (~explained).astype(np.float64)
        # Linear layer: mean of squared envelope-spectrum magnitude over residual bins
        self.resid = nn.Linear(F, 1, bias=False)
        with torch.no_grad():
            self.resid.weight.copy_(torch.tensor(resid[None] / resid.sum(), dtype=torch.float32))
        self.resid.weight.requires_grad_(False)
        # --- fixed random phases for the surrogates (uniform on [0, 2pi)) ---
        # DC and Nyquist bins must stay real for a real signal: phase 0 there.
        g = torch.Generator().manual_seed(PHASE_SEED)
        nf = WIN // 2 + 1
        ph = torch.rand(NS, nf, generator=g) * (2 * math.pi)
        ph[:, 0] = 0.0
        ph[:, -1] = 0.0
        self.register_buffer("rot_re", torch.cos(ph))
        self.register_buffer("rot_im", torch.sin(ph))

    def _mod_index(self, x):
        """Residual envelope modulation index per band: rms of the envelope spectrum on
        the non-explained bins divided by the envelope mean (scale invariant)."""
        b = self.base
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))                            # (B, K, L) envelope
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, b.F)
        p = self.resid(m * m).squeeze(-1)                 # mean residual power
        mean_e = e.mean(-1)
        return torch.sqrt(p) / mean_e, mean_e

    def _surrogates(self, x):
        """Same amplitude spectrum, random phases: stationary Gaussian twin of x."""
        X = torch.fft.rfft(x, dim=-1)                     # (B, 1, nf)
        amp = X.abs()                                     # (B, 1, nf)
        re = amp * self.rot_re[None]                      # (B, NS, nf)
        im = amp * self.rot_im[None]
        s = torch.fft.irfft(torch.complex(re, im), n=WIN, dim=-1)
        return s.reshape(-1, 1, WIN)                      # (B*NS, 1, WIN)

    def forward(self, x, return_scores=False):
        out, sc = self.base(x, return_scores=True)         # v1 logits and scores
        mi, mean_e = self._mod_index(x)
        ms, _ = self._mod_index(self._surrogates(x))
        ms = ms.view(x.shape[0], NS, -1).mean(1)           # same-spectrum Gaussian reference
        rel = mi / ms                                      # 1.0 == stationary Gaussian
        valid = mean_e >= BAND_FLOOR * mean_e.max(dim=1, keepdim=True).values
        rel = torch.where(valid, rel, torch.zeros_like(rel))
        s = rel.max(dim=1).values                          # strongest valid band
        b_anom = TAU + torch.clamp(BETA * (s - S_TH), max=CAP)
        out = out.clone()
        out[:, 2] = torch.maximum(out[:, 2], b_anom)
        if return_scores:
            return out, sc, s
        return out
