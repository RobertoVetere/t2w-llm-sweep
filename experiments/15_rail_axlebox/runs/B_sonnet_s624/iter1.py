"""iter1: v1 (unchanged, per 0.5 s chunk) + a cage-modulation branch for roller/ball faults, run on the whole 4 s window.

Physics: a rolling element carries its defect around with the cage (FTF). The defect strikes both races at ~2*BSF, but
only while the element is inside the load zone, i.e. once per cage revolution, so the impact train is amplitude
modulated at FTF (and 2*FTF ...). An outer-race defect is fixed (no cage modulation), an inner-race defect is modulated
by the shaft (1x) not by the cage. The v1 branch cannot see this: it needs a resolution < 1 Hz (0.5 s chunks give 2 Hz,
and its grid starts at 5 Hz, while FTF is only ~3 Hz at 500 rpm) and it looks only for BSF lines, which are smeared.
New branch: band-pass -> rectify -> low-pass/decimate (same style as v1) -> Fourier projections over the whole
4 s window -> modulus -> ratio of the FTF and 2*FTF lines to the median of the envelope spectrum -> max over bands.
All layers are fixed standard torch layers; every number below has a stated formula.
"""
import math
import numpy as np
import torch, torch.nn as nn
import t2w_base as tb
from t2w_base import fault_orders, bandpass, FS, POOL, FENV, TAPS, HandNet

# Bands >= 3 kHz only: below that the housing/structure resonances give cage-like low-frequency envelope lines even
# on healthy boxes (a physical argument: defect impacts excite resonances, structure noise lives at low frequency).
CBANDS = [(3000, 6000), (6000, 10000), (10000, 16000)]
DF = 0.25                      # envelope-spectrum grid = 1/T for T = 4 s (formula, not tuned)
FREF = (2.0, 100.0)            # Hz: range used for the median noise floor of the envelope spectrum
TOL_REL, TOL_ABS = 0.03, DF    # peak search window: 3 % of the line (cage slip / speed error) + one bin
S0 = 5.0                       # line/median ratio at which a cage line is declared a fault: a random line of the
                               # Rayleigh-like noise floor reaches ~2-3x median in ~10 bins; 5x is clearly above it
GAIN = 0.5                     # logit slope per unit of ratio above S0 (Normal logit is TAU = 3)


class CageBranch(nn.Module):
    def __init__(self, rpm, n=192000):
        super().__init__()
        fr = rpm / 60.0
        o = fault_orders()
        K = len(CBANDS)
        self.K = K
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        self.ab = nn.Conv1d(2 * K, K, 1, bias=False)
        w = np.zeros((2 * K, 1, TAPS)); a = np.zeros((K, 2 * K, 1))
        for k, (lo, hi) in enumerate(CBANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h; w[2 * k + 1, 0] = -h      # +h / -h pair, ReLU then sum = |y|
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (n - TAPS + 1) // POOL
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        grid = np.arange(DF, FREF[1] + 1e-9, DF)
        self.grid = grid
        P = np.zeros((2 * len(grid), L))
        for i, f in enumerate(grid):
            for j, fn in enumerate((np.cos, np.sin)):
                v = hann * fn(2 * np.pi * f * tt)
                P[2 * i + j] = (v - v.mean() * hann / hann.mean()) / hann.sum()   # no DC leakage
        self.four = nn.Linear(L, 2 * len(grid), bias=False)
        # mask of the noise-floor bins and of the signal bins (FTF, 2 FTF)
        ref = (grid >= FREF[0])
        sig = np.zeros((2, len(grid)), bool)
        for q, m in enumerate((1, 2)):
            f0 = m * o["ftf"] * fr
            sig[q] = np.abs(grid - f0) <= TOL_REL * f0 + TOL_ABS
        self.register_buffer("ref", torch.tensor(ref))
        self.register_buffer("sig", torch.tensor(sig))
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.ab.weight.copy_(torch.tensor(a, dtype=torch.float32))
            self.four.weight.copy_(torch.tensor(P, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def score(self, x):                                    # (B,1,N) -> (B,) mean ratio of FTF & 2FTF lines, best band
        e = self.pool(self.ab(torch.relu(self.fb(x))))       # (B,K,L)
        c = self.four(e).view(e.shape[0], self.K, -1, 2)
        amp = torch.sqrt((c ** 2).sum(-1) + 1e-20)            # (B,K,G)
        med = amp[..., self.ref].median(dim=-1).values        # noise floor
        lines = torch.stack([amp[..., self.sig[q]].max(-1).values for q in range(2)], -1)   # (B,K,2)
        r = (lines / med.unsqueeze(-1)).mean(-1)              # both cage harmonics must be present
        return r.max(dim=1).values

    def forward(self, x):
        return self.score(x)


def _build_v1(rpm):
    # v1 fails to build at high speed (its 600 Hz envelope grid lacks e.g. 3*BPFI at 2000 rpm). Physical fix: extend the
    # grid up to 0.95 of the envelope Nyquist (FENV/2 = 750 Hz) and drop harmonics that still fall outside it
    # (weights are renormalised by v1). Behaviour at the original speeds (all lines < 600 Hz) is unchanged.
    old_grid, old_tpl = tb.FGRID, tb.templates
    fmax = 0.95 * FENV / 2
    tb.FGRID = np.arange(5.0, fmax + 1e-9, 1.0)
    fr = rpm / 60.0
    tb.templates = lambda: {c: [(m, w) for m, w in v if m * fr <= fmax - 3] for c, v in old_tpl().items()}
    try:
        return HandNet(rpm)
    finally:
        tb.FGRID, tb.templates = old_grid, old_tpl


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.v1 = _build_v1(rpm)
        self.cage = CageBranch(rpm)

    def forward(self, x):
        B, _, N = x.shape
        k = N // tb.WIN
        out = self.v1(x[:, :, :k * tb.WIN].reshape(B * k, 1, tb.WIN)).reshape(B, k, -1).mean(1)
        s = self.cage(x)
        b = tb.TAU + GAIN * (s - S0)                            # equals Normal's logit exactly at ratio S0
        outB = torch.maximum(out[:, 2], b)
        return torch.cat([out[:, :2], outB.unsqueeze(1), out[:, 3:]], 1)
