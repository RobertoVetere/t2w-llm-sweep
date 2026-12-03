"""Bearing network, iteration 1 (railway axlebox, 4 s windows at 48 kHz).

Same physical pipeline as v1 (band-pass filter bank -> rectification -> low-pass/decimation = envelope ->
envelope spectrum -> energy at the kinematic fault lines), with these changes (see REASONING_iter1.md):

  1. The envelope spectrum is computed over the WHOLE 4 s window (0.25 Hz resolution) instead of averaging logits of
     eight 0.5 s chunks (2 Hz resolution, grid starting at 5 Hz). At axle speeds of 200-2000 rpm the cage frequency
     (FTF ~ 0.41x) is 1.4-14 Hz and could not be seen at all by v1.
  2. Line strength is measured as peak / median of the envelope spectrum (robust noise floor) instead of a z-score,
     and converted to evidence with a noise ceiling derived from Rayleigh statistics.
  3. Rolling-element evidence now includes the cage-rate modulation (FTF, 2FTF): a defect on a roller travels with the
     cage, so it enters and leaves the load zone once per cage revolution. A defect on the stationary outer ring cannot
     produce cage-rate modulation, so the part of the roller-pass (BPFO = Z*FTF) evidence that is accompanied by
     cage-rate modulation is attributed to the rolling elements, not to the outer race ("explaining away").
  4. Bands start at 2 kHz: below that the housing response is dominated by wheel/rail running vibration.

All fault frequencies come from t2w_base.fault_orders(); nothing is fitted to data.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass, TAPS, FS

POOL = 32                                   # envelope at 48000/32 = 1500 Hz (Nyquist 750 Hz > 3*BPFO at 2000 rpm)
FENV = FS / POOL
PAD = 4                                     # zero-padding factor of the envelope FFT: interpolates the spectrum so a
                                            # line falling between two 0.25 Hz bins is not under-read (Hann scalloping
                                            # loss 1.4 dB -> <0.1 dB); it does not change resolution.
# Resonance bands of the housing excited by the impacts. Lower edge 2 kHz: below it the axlebox response is dominated by
# wheel-rail and suspension running vibration, which carries rotation-related modulations unrelated to bearing damage.
# Upper edge 20 kHz: anti-alias / accelerometer mounted-resonance limit at 48 kHz sampling.
BANDS = [(2000, 5000), (5000, 9000), (9000, 14000), (14000, 20000)]
# Noise ceiling of a line, in units of the spectrum median. For pure noise the envelope-spectrum magnitude in one bin is
# Rayleigh distributed; with the median as unit, P(r > R) = 2**(-R**2). R0 = 3 gives p = 2e-3 per bin, i.e. < 5 % for the
# largest of the ~20 independent bins inspected inside one tolerance window: below R0 a peak is not evidence.
R0 = 3.0
# Decision threshold for "Normal": a fault family must exceed the noise ceiling by, on average, one median unit per line
# (all lines at >= 4x median: Rayleigh p = 2**-16 per bin). Weaker evidence is not enough to call a fault.
T_NORMAL = 1.0
# Kinematic tolerance: rolling elements and cage slip by 1-2 % relative to the ideal kinematics, and the axle speed varies
# slightly within 4 s; 1.5 % of the line frequency plus one FFT bin (0.25 Hz) of the 4 s window.
SLIP = 0.015
DF = 1.0 / 4.0


class Net(nn.Module):
    def __init__(self, rpm, win=192000):
        super().__init__()
        fr = rpm / 60.0
        o = fault_orders()
        K = len(BANDS)
        self.K = K
        # 1) filter bank as pairs +h/-h so that ReLU(+y) + ReLU(-y) = |y| (full-wave rectification)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)      # low-pass + decimation: envelope
        L = (win - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        nfft = PAD * L
        self.nfft = nfft
        fgrid = np.fft.rfftfreq(nfft, 1.0 / FENV)

        # 2) kinematic lines (orders of shaft speed) and their weight inside each family
        ftf, bsf, bpfo, bpfi = o["ftf"], o["bsf"], o["bpfo"], o["bpfi"]
        fam = {
            # cage-rate modulation: a roller defect enters/leaves the load zone once per cage turn
            "CAGE": [(ftf, 1.0), (2 * ftf, 1.0)],
            # roller spin: the defect strikes both races once per roller turn -> 2*BSF, with cage sidebands,
            # its 2nd harmonic, and BSF itself (unequal impacts on the two races)
            "BSF": [(2 * bsf, 1.0), (2 * bsf - ftf, 0.5), (2 * bsf + ftf, 0.5), (4 * bsf, 0.5), (bsf, 0.5)],
            # outer race: stationary defect, impacts at Z*FTF and harmonics, no modulation
            "OR": [(bpfo, 1.0), (2 * bpfo, 1.0), (3 * bpfo, 0.5)],
            # inner race: defect rotates with the shaft -> 1x sidebands from the load zone
            "IR": [(bpfi, 1.0), (2 * bpfi, 0.5), (bpfi - 1, 0.5), (bpfi + 1, 0.5)],
        }
        self.fams = list(fam.keys())
        lines, fam_w = [], []
        for name in self.fams:
            for mult, wt in fam[name]:
                lines.append(mult * fr)
            ws = np.array([wt for _, wt in fam[name]])
            fam_w.append(ws / ws.sum())          # weighted mean of the line evidences of a family
        # tolerance window of each line (masked max = peak picking inside the window)
        M = np.full((len(lines), len(fgrid)), -1e9)
        for i, f0 in enumerate(lines):
            tol = SLIP * f0 + DF
            idx = np.where(np.abs(fgrid - f0) <= tol)[0]
            M[i, idx] = 0.0
        self.register_buffer("linemask", torch.tensor(M, dtype=torch.float32))
        # noise-floor region: from 0.2x shaft (above slow speed/load fluctuations) up to 5 % above the highest line,
        # capped below the envelope Nyquist
        fmax = min(1.05 * max(lines) + 1.0, 0.95 * FENV / 2)
        fl = np.where((fgrid >= 0.2 * fr) & (fgrid <= fmax))[0]
        self.f_lo, self.f_hi = int(fl[0]), int(fl[-1]) + 1
        Wf = np.zeros((len(self.fams), len(lines)))
        s = 0
        for c, ws in enumerate(fam_w):
            Wf[c, s:s + len(ws)] = ws
            s += len(ws)
        self.famsum = nn.Linear(len(lines), len(self.fams), bias=False)

        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.famsum, Wf)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def family_scores(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                               # (B, K, L) envelope per band
        e = e - e.mean(dim=-1, keepdim=True)                       # remove DC (mean impact energy)
        E = torch.fft.rfft(e * self.hann, n=self.nfft).abs()       # envelope spectrum, 0.25 Hz resolution
        floor = E[..., self.f_lo:self.f_hi].median(dim=-1, keepdim=True).values + 1e-12
        r = E / floor                                              # line strength in units of the noise median
        pk = (r.unsqueeze(2) + self.linemask).max(dim=-1).values   # (B, K, nlines): peak in each tolerance window
        ev = torch.relu(pk - R0)                                   # evidence above the Rayleigh noise ceiling
        fs = self.famsum(ev)                                       # (B, K, 4) weighted mean per family and band
        return fs.max(dim=1).values                                # best band (the most excited resonance)

    def forward(self, x):
        s = self.family_scores(x)
        cage, bsf, orr, ir = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        # Explaining away: roller-pass (Z*FTF) energy that comes with cage-rate modulation is produced by something
        # that rotates with the cage (a damaged roller perturbing load sharing as it crosses the load zone), not by the
        # stationary outer ring. The shared part min(OR, CAGE) is moved from OR to B (weight 1, no tuning).
        shared = torch.minimum(orr, cage)
        logit_b = cage + bsf + shared
        logit_or = orr - shared
        logit_ir = ir
        logit_n = torch.full_like(ir, T_NORMAL)
        return torch.stack([logit_n, logit_ir, logit_b, logit_or], dim=1)
