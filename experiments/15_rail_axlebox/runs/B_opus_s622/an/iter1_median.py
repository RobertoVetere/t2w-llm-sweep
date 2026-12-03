"""Axlebox bearing network, iteration 1 (written by reasoning, no fitting).

Changes with respect to the deployed v1 (`t2w_base.Net`), all motivated by low axle speed and by the physics
of a rolling-element (roller) defect:

  * The whole 4 s window is analysed at once (spectral resolution 1/4 s = 0.25 Hz) instead of eight 0.5 s chunks
    (2 Hz resolution).  At 500 rpm the cage (FTF) sidebands are only 3.4 Hz apart and at 200 rpm 1.4 Hz apart,
    so 0.5 s chunks cannot resolve them, and the v1 grid also started at 5 Hz.
  * Band-pass + Hilbert envelope done exactly in the frequency domain (analytic signal), for a bank of
    overlapping bands covering the structural resonances 1-22 kHz.
  * The envelope spectrum is normalised by a LOCAL noise floor (median over a +-50 % neighbourhood in frequency,
    i.e. a fixed band in orders, so it scales with speed) instead of a global z-score.  Railway envelope spectra
    have a strongly coloured floor (track/wheel impacts), a local CFAR floor removes that colour.
  * Each class is scored with an energy detector (pooled normalised power over a set of bins) instead of the
    single highest bin.  A roller defect does not give a sharp line: roller slip smears 2xBSF and the cage carries
    the defect in and out of the load zone, spreading the energy over 2xBSF +- FTF.  Energy pooling over that
    cluster is the matched statistic for such a smeared signature; for a sharp race line it reduces to the line.
  * Bins that belong to other known sources are removed from each class set: shaft harmonics (wheel
    out-of-roundness, unbalance), and the lines of the other fault families, so the class sets are disjoint.
  * Root-cause rule: if the cage-borne roller signature is significant, the roller class wins over race lines
    (a damaged roller strikes both races once per roller turn and its debris dents them, so race lines can be
    secondary; a race defect never produces a cage-modulated 2xBSF cluster).

All frequencies come from t2w_base.fault_orders() and the speed; nothing is fitted.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders

FS = 48000                 # sampling rate of the axlebox accelerometer (Hz)
NWIN = 192000              # 4 s window
CLASSES = ["Normal", "IR", "B", "OR"]

# Band bank: overlapping (about half-octave to octave) bands from 1 to 22 kHz. The impact energy of a bearing
# defect appears around whichever structural resonance of the housing it excites, which is not known a priori
# for a new axlebox, so every band is analysed and the best band is kept (as in v1).  Lowest edge 1 kHz: below it
# the signal is dominated by running/track vibration, not by impacts.  Widths >= 1 kHz so that the envelope can
# contain modulation frequencies up to the highest template line (3*BPFI at 2000 rpm ~ 0.9 kHz).
BANDS = [(1000, 2000), (1500, 3000), (2000, 4000), (3000, 6000), (4000, 8000),
         (6000, 10000), (8000, 12000), (10000, 16000), (16000, 22000)]
EDGE = 200.0               # Hz, half-cosine taper of the band edges (avoids ringing of a brick-wall mask)

SLIP_RACE = 0.02           # race lines (BPFO = Z*FTF, BPFI) move with cage slip: 1-2 % in practice -> 2 %
SLIP_ROLL_LO = 0.03        # roller spin (BSF) slips more and only downwards (rollers lag): -3 % ...
SLIP_ROLL_HI = 0.01        # ... and +1 % for geometry tolerance (effective contact angle / diameter)
GUARD = 1.0                # exclusion guard around race-line families when collecting roller evidence (see below)
SHAFT_TOL = 0.005          # shaft harmonics are exact (synchronous); 0.5 % covers speed drift over 4 s
NBIN_TOL = 2               # +-2 bins: Hann main lobe half-width, so a line between bins is fully captured
FLOOR_RATIO = 1.5          # local noise floor: median over [f/1.5, 1.5 f] (constant width in orders/log-freq)
FLOOR_SAMPLES = 101        # bins sampled uniformly in that range to compute the median
HANN_ENBW = 1.5            # Hann window equivalent noise bandwidth in bins -> independent bins = n / 1.5

# Decision threshold on the detector z-scores.  For white noise every statistic is ~N(0,1); 5 sigma is a strict
# detection level for the 9 bands x 3 classes = 27 tests (false-alarm probability ~1e-5 per window).  The local
# (CFAR) floor removes most of the colour of the railway envelope, but not all (wheel/track modulations that are not
# exact shaft harmonics), so one more sigma of margin is added: TAU = 6.
TAU = 6.0


def _band_mask(freqs, lo, hi):
    m = np.zeros_like(freqs)
    inner = (freqs >= lo + EDGE) & (freqs <= hi - EDGE)
    m[inner] = 1.0
    up = (freqs > lo - EDGE) & (freqs < lo + EDGE)
    m[up] = 0.5 - 0.5 * np.cos(np.pi * (freqs[up] - (lo - EDGE)) / (2 * EDGE))
    dn = (freqs > hi - EDGE) & (freqs < hi + EDGE)
    m[dn] = 0.5 + 0.5 * np.cos(np.pi * (freqs[dn] - (hi - EDGE)) / (2 * EDGE))
    return m


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        o = fault_orders()
        bpfo, bpfi, bsf, ftf = o["bpfo"] * fr, o["bpfi"] * fr, o["bsf"] * fr, o["ftf"] * fr
        N = NWIN
        df = FS / N
        f_raw = np.fft.rfftfreq(N, 1.0 / FS)

        # --- 1) band masks for the analytic signal (one-sided spectrum x2, negative freqs 0) ---------------
        masks = np.stack([_band_mask(f_raw, lo, hi) for lo, hi in BANDS])     # (K, N/2+1)
        self.register_buffer("masks", torch.tensor(2.0 * masks, dtype=torch.float32))
        self.register_buffer("hann", torch.tensor(np.hanning(N), dtype=torch.float32))

        # --- 2) envelope-spectrum bins that are needed -------------------------------------------------------
        def tol(f, slip=SLIP_RACE):
            return slip * f + NBIN_TOL * df

        def lines_mask(intervals):
            m = np.zeros(len(f_raw), bool)
            for lo, hi in intervals:
                m |= (f_raw >= lo) & (f_raw <= hi)
            return m

        # Outer race: stationary defect in the load zone -> BPFO and harmonics, no shaft modulation.
        or_lines = [h * bpfo for h in (1, 2, 3)]
        OR = lines_mask([(f - tol(f), f + tol(f)) for f in or_lines])
        # Inner race: defect rotates with the shaft through the load zone -> BPFI, 2BPFI and 1x sidebands.
        ir_lines = [bpfi, 2 * bpfi, bpfi - fr, bpfi + fr]
        IR = lines_mask([(f - tol(f), f + tol(f)) for f in ir_lines])
        # Rolling element: defect hits inner and outer race once per roller turn -> 2xBSF (and 4xBSF), carried by
        # the cage through the load zone -> +-FTF sidebands; roller slip lowers and smears it.
        B = lines_mask([(h * 2 * bsf * (1 - SLIP_ROLL_LO) - ftf - NBIN_TOL * df,
                         h * 2 * bsf * (1 + SLIP_ROLL_HI) + ftf + NBIN_TOL * df) for h in (1, 2)])

        # Bins explained by other sources, removed so the class sets are disjoint and do not see them:
        fmax = 1.1 * max(or_lines + ir_lines + [4 * bsf * (1 + SLIP_ROLL_HI) + ftf])
        shaft = lines_mask([(k * fr - SHAFT_TOL * k * fr - df, k * fr + SHAFT_TOL * k * fr + df)
                            for k in range(1, int(fmax / fr) + 2)])
        # Inner-race family (h*BPFI +- k*1x, |k|<=2: the defect rotates with the shaft; the load-zone modulation is a
        # periodic pulse at 1x whose first two harmonics carry most of its energy) and outer-race family (h*BPFO:
        # the defect is stationary in the load zone, so no shaft sidebands): a strong race defect puts energy
        # there, which must not be read as roller evidence.
        # Guard of GUARD x the line tolerance: a strong race line is never perfectly sharp (cage-speed wander and
        # impact-interval jitter smear the h-th harmonic by ~h x the jitter, and the Hann skirt leaks), so its
        # skirt must not be read as roller evidence.  The race scores themselves use the plain tolerance.
        ir_fam = lines_mask([(h * bpfi + k * fr - GUARD * tol(h * bpfi), h * bpfi + k * fr + GUARD * tol(h * bpfi))
                             for h in (1, 2, 3) for k in range(-2, 3)])
        or_fam = lines_mask([(h * bpfo - GUARD * tol(h * bpfo), h * bpfo + GUARD * tol(h * bpfo)) for h in (1, 2, 3)])
        # The fundamental FTF line and its first harmonics are present in healthy bearings (cage) -> never evidence.
        B_ = B & ~ir_fam & ~or_fam & ~shaft
        IR_ = IR & ~OR & ~B_ & ~shaft      # race sets exclude the other race lines and the roller bins actually used
        OR_ = OR & ~IR & ~B_ & ~shaft
        sets = []
        for m, full in ((IR_, IR), (B_, B), (OR_, OR)):
            if m.sum() == 0:            # geometry where every bin coincides with another source: keep the raw set
                m = full & ~shaft if (full & ~shaft).sum() else full
            sets.append(np.where(m)[0])

        used = np.unique(np.concatenate(sets))
        self.nmax = int(np.ceil(fmax * FLOOR_RATIO / df)) + 2              # spectrum bins kept (0..nmax-1)
        # local floor sample indices for each used bin
        fl = np.zeros((len(used), FLOOR_SAMPLES), dtype=np.int64)
        for r, k in enumerate(used):
            lo = max(int(np.floor(f_raw[k] / FLOOR_RATIO / df)), 1)
            hi = min(int(np.ceil(f_raw[k] * FLOOR_RATIO / df)), self.nmax - 1)
            fl[r] = np.round(np.linspace(lo, hi, FLOOR_SAMPLES)).astype(np.int64)
        self.register_buffer("used", torch.tensor(used, dtype=torch.long))
        self.register_buffer("floor_idx", torch.tensor(fl, dtype=torch.long))
        # class membership matrix over the used bins, rows = IR, B, OR; each row averages its bins
        A = np.zeros((3, len(used)))
        pos = {k: r for r, k in enumerate(used)}
        nn_ = []
        for c, s in enumerate(sets):
            for k in s:
                A[c, pos[k]] = 1.0 / len(s)
            nn_.append(len(s))
        self.register_buffer("avg", torch.tensor(A, dtype=torch.float32))
        # z = (mean - 1) * sqrt(n_independent): mean of an exponential variable with unit mean over n_eff bins
        self.register_buffer("sqrt_neff", torch.tensor(np.sqrt(np.array(nn_) / HANN_ENBW), dtype=torch.float32))
        # Roller bins as positions in `used`, for the median statistic (see forward).
        self.register_buffer("bpos", torch.tensor([pos[k] for k in sets[1]], dtype=torch.long))
        self.class_bins = {c: n for c, n in zip(["IR", "B", "OR"], nn_)}

        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        """Per-band energy z-scores (B, K, 3) for IR, B, OR."""
        x = x[:, 0, :NWIN].float()
        Bn, N = x.shape
        X = torch.fft.rfft(x)                                        # (B, N/2+1)
        Z = X[:, None, :] * self.masks[None]                         # (B, K, N/2+1) one-sided x2 -> analytic
        full = torch.zeros(Bn, Z.shape[1], N, dtype=Z.dtype, device=x.device)
        full[..., :Z.shape[-1]] = Z
        env = torch.fft.ifft(full).abs()                             # Hilbert envelope per band
        env = env - env.mean(-1, keepdim=True)                       # remove DC
        E = torch.fft.rfft(env * self.hann)[..., :self.nmax]
        P = E.real ** 2 + E.imag ** 2                                # envelope power spectrum
        floor = P[..., self.floor_idx].median(-1).values             # local median floor (B, K, U)
        # exponential (chi2, 2 dof) noise: mean = median / ln 2 -> divide by that so noise has unit mean
        Pn = P[..., self.used] / (floor / math.log(2.0) + 1e-30)
        m = Pn @ self.avg.T                                          # (B, K, 3) mean normalised power per class
        z = (m - 1.0) * self.sqrt_neff
        # Roller evidence = MEDIAN of the normalised power over the roller cluster.  Roller slip and the cage carrying
        # the defect through the load zone SMEAR the energy over the whole 2xBSF +- FTF cluster, so most of its bins
        # are raised; isolated sharp lines that leak in from a race defect (or from any other periodic source) raise
        # only a few bins and leave the median unchanged.  For n_eff unit-mean exponential bins the sample median is
        # ~N(ln 2, 1/n_eff)  (density at the median = 1/2  ->  var = 1/(4 * 0.25 * n_eff)).
        med = Pn[..., self.bpos].median(-1).values
        zB = (med - math.log(2.0)) * self.sqrt_neff[1]
        return torch.stack([z[..., 0], zB, z[..., 2]], dim=-1)

    def forward(self, x):
        z = self.scores(x).max(dim=1).values                         # best band (as v1)
        zIR, zB, zOR = z[:, 0], z[:, 1], z[:, 2]
        # Root-cause rule: a significant smeared, cage-borne roller signature is placed above the race scores
        # (+1 margin).  A damaged roller strikes both races once per roller turn and its debris dents them, so race
        # lines can be secondary to it; a race defect alone cannot raise the median of the roller cluster.
        roller = (zB > TAU).float()
        zB = zB + roller * torch.relu(torch.maximum(zIR, zOR) - zB + 1.0)
        normal = torch.full_like(zB, TAU)                            # Normal = constant threshold (as v1)
        return torch.stack([normal, zIR, zB, zOR], dim=1)
