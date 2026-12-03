"""Bearing network, iteration 1 (railway axlebox, low speed). Written by reasoning from bearing physics; nothing fitted.

Changes with respect to the deployed v1 (`t2w_base.Net`), all explained in REASONING_iter1.md:
  1. One envelope spectrum over the WHOLE 4 s window instead of eight 0.5 s chunks.  At axle speeds of a few hundred
     rpm a 0.5 s chunk gives 2 Hz resolution, i.e. 0.24 shaft orders at 500 rpm, coarser than the cage frequency
     (0.41 orders) that separates the roller-fault sidebands; 4 s gives 0.25 Hz.
  2. The envelope spectrum starts near 0 Hz (v1 started at 5 Hz, which is above the cage frequency at <700 rpm) and
     reaches 1500 Hz (envelope rate 3 kHz) so that 3xBPFI stays below Nyquist up to 2000 rpm for any common bearing.
  3. Each line is measured against the LOCAL noise floor (running median over +-1 shaft order) instead of a global
     z-score over 5-600 Hz: the envelope background of a railway axlebox is strongly coloured (wheel/rail and
     suspension excitation), so a global mean/std is dominated by the low-frequency hump.
  4. Rolling-element class: besides the roller-spin family (BSF, 2BSF, 4BSF) of v1, a roller defect enters and leaves
     the load zone once per CAGE revolution, so its impacts are amplitude-modulated at FTF: the envelope spectrum shows
     a line at FTF (and 2FTF) and sidebands k*2BSF +- FTF.  A second B detector requires BOTH the cage modulation AND
     the spin family + sidebands (logical AND = min), so a structural line near FTF alone cannot raise a B alarm.
IR and OR keep v1's harmonic templates and weights; only the measurement (resolution, local floor) changes.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from t2w_base import fault_orders, bandpass, BANDS, TAPS, FS

WIN_DEPLOY = 192000          # 4 s at 48 kHz
POOL = 16                    # envelope rate 48000/16 = 3000 Hz -> Nyquist 1500 Hz; 3*BPFI of a 20-element bearing
                             # at 2000 rpm is ~1150 Hz, so every template line stays inside the band.
FENV = FS / POOL
NYQ_USE = 0.9 * FENV / 2     # lines above 90 % of Nyquist are dropped (AvgPool anti-alias roll-off is not flat there)

# Normal logit.  Every line is scored as R = (peak amplitude within the tolerance window) / (local median amplitude).
# For a pure-noise envelope spectrum the amplitude in a bin is Rayleigh distributed, so P(A/median > r) =
# exp(-r^2 ln 2); at r = 3 this is 0.2 % per bin, and a class score is the weighted mean of 2-4 lines, so a mean of
# 3 is essentially never reached by noise (healthy windows sit at 1.5-2.5) while a real line family exceeds it.
TAU = 3.0

SLIP = 0.01                  # relative tolerance on a line: rolling elements/cage slip ~1 % w.r.t. kinematics (as v1)
BG_ORDERS = 2.0              # half-width of the running-median noise floor, in shaft orders: wide enough to hold
                             # >= ~27 bins at 200 rpm (median insensitive to the line itself), narrow enough to
                             # follow the coloured background.
DC_BINS = 3                  # Hann main lobe of the removed DC spans +-2 bins: these bins are excluded from the floor


def line_sets():
    """(name, [(order, weight)]) for every family.  All orders from fault_orders(); weights from physics:
    fundamental/strongest harmonics weight 1, weaker sidebands / sub-harmonics 0.5 (as in v1)."""
    o = fault_orders()
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    return {
        # v1 templates (unchanged)
        "IR":   [(bpfi, 1.0), (3 * bpfi, 1.0), (bpfi - 1, 0.5), (bpfi + 1, 0.5)],   # IR: BPFI, 1x-modulated
        "OR":   [(bpfo, 1.0), (2 * bpfo, 1.0)],                                       # OR: stationary in load zone
        "SPIN": [(2 * bsf, 1.0), (4 * bsf, 1.0), (bsf, 0.5)],                         # defect hits both races: 2xBSF
        # new: cage modulation of a rolling-element defect
        "SIDE": [(2 * bsf - ftf, 1.0), (2 * bsf + ftf, 1.0), (4 * bsf - ftf, 1.0), (4 * bsf + ftf, 1.0)],
        "CAGE": [(ftf, 1.0), (2 * ftf, 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) band-pass filter bank (same bands and FIR design as v1), +h/-h pairs -> ReLU -> pair sum = |y|
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 2) low-pass + decimation of the rectified signal -> envelope at 3 kHz
        self.pool = nn.AvgPool1d(POOL, POOL)
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)
        self._geom_n = None
        self._build(WIN_DEPLOY)

    def _build(self, N):
        """Spectral geometry for an input of N samples: Hann window, bin indices of every line, floor width."""
        L = (N - TAPS + 1) // POOL
        df = FENV / L
        nf = L // 2 + 1
        self.L, self.df, self.nf = L, df, nf
        self.hann = torch.tensor(np.hanning(L), dtype=torch.float32)
        hw = int(round(BG_ORDERS * self.fr / df))        # floor half-width in bins
        self.bg_half = max(hw, 8)                        # never fewer than 17 bins in the median
        fgrid = np.arange(nf) * df
        self.fams = {}
        imax = 0
        for name, lines in line_sets().items():
            idx, wts = [], []
            for order, wt in lines:
                f0 = order * self.fr
                if f0 <= DC_BINS * df or f0 > NYQ_USE:
                    continue                             # line outside the measurable band: drop it
                tol = SLIP * f0 + df                     # slip + one bin of leakage
                ii = np.where(np.abs(fgrid - f0) <= tol)[0]
                idx.append(torch.tensor(ii, dtype=torch.long))
                imax = max(imax, int(ii.max()))
                wts.append(wt)
            wts = np.array(wts, dtype=np.float64)
            self.fams[name] = (idx, torch.tensor(wts / wts.sum(), dtype=torch.float32))
        self.nuse = min(nf, imax + self.bg_half + 2)    # only the bins the lines and their floors need
        self._geom_n = N

    def _floor(self, A):
        """Running median of the amplitude spectrum over +-BG_ORDERS shaft orders, DC lobe excluded."""
        h = self.bg_half
        Am = A.clone()
        Am[..., :DC_BINS] = float("nan")
        P = Fn.pad(Am, (h, h), value=float("nan"))
        U = P.unfold(-1, 2 * h + 1, 1)                   # (B, K, nf, 2h+1)
        med = torch.nanmedian(U, dim=-1).values
        return med.clamp_min(1e-12)

    def family_scores(self, x):
        if x.shape[-1] != self._geom_n:
            self._build(x.shape[-1])
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                     # (B, K, L) envelope per band
        e = e - e.mean(-1, keepdim=True)                 # remove DC (mean rectified level)
        A = torch.fft.rfft(e * self.hann, dim=-1).abs()[..., :self.nuse]   # amplitude spectrum, 0.25 Hz bins (4 s)
        R = A / self._floor(A)                           # line-to-local-floor ratio
        out = {}
        for name, (idx, wts) in self.fams.items():
            vals = torch.stack([R[..., ii].max(-1).values for ii in idx], -1)   # (B, K, nlines)
            out[name] = (vals * wts).sum(-1)             # weighted mean over the family, per band
        return out

    def forward(self, x):
        s = self.family_scores(x)
        ir, orr, spin = s["IR"], s["OR"], s["SPIN"]
        # roller defect with cage modulation: needs cage lines AND (spin family + sidebands); min = logical AND
        bmod = torch.minimum(s["CAGE"], 0.5 * (spin + s["SIDE"]))
        b = torch.maximum(spin, bmod)                    # v1's spin detector kept for unmodulated ball faults
        sc = torch.stack([ir, b, orr], -1).max(dim=1).values   # best band (as v1)
        normal = torch.full_like(sc[:, :1], TAU)
        return torch.cat([normal, sc], -1)
