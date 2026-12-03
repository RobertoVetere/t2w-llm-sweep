"""Physics-only MCSA fault classifier for squirrel-cage induction motors.

Logit order: 0 Healthy, 1 (computed by brb_logit), 2 VU (supply voltage unbalance),
3 SE (static eccentricity).
No parameter is learned: every number below comes from a formula or a physical argument
written next to it (see REASONING_v1.md for the long version).

Convention for all fault logits:  logit = (metric_dB - threshold_dB) / DB_PER_LOGIT,
and the Healthy logit is the constant 0, so a fault wins exactly when its metric is above
its physical threshold and above the other faults' normalised excess.
"""
import math

import torch

FS = 3200.0  # Hz, sampling rate fixed by the interface

# Fundamental search band: inverter-fed machines run from about 15 Hz to 60 Hz; a margin of
# 1/3 octave below and 25 % above keeps the true line inside the band while still excluding
# DC drift (< 10 Hz) and the 3rd harmonic of a 60 Hz supply (180 Hz).
F_SEARCH_LO = 10.0  # Hz
F_SEARCH_HI = 75.0  # Hz

# Zero-padding factor of the FFTs: 8x interpolates the spectrum to 1/8 of a bin, so the
# scalloping loss of a Hann window at the nearest grid point is < 0.03 dB (sinc^2 curvature),
# negligible against the 3 dB logit scale.
PAD = 8

# One logit unit = 3 dB (factor sqrt(2) in amplitude). The severity tables used in MCSA
# practice are 6 dB wide per class, so 3 dB = half a class: a metric one full class above its
# threshold gives logit +2 (softmax probability ~ 0.88 against Healthy).
DB_PER_LOGIT = 3.0

# Logits are clipped to +-LOGIT_CLIP so that -inf dB (exactly zero sidebands) stays finite.
LOGIT_CLIP = 50.0
# Value of a detector that cannot exist with the available channels: below -LOGIT_CLIP, so it
# can never beat the Healthy logit (0) or any clipped detector.
LOGIT_ABSENT = -2.0 * LOGIT_CLIP

# Search half-width of the slip-frequency range. In steady state with an inverter the motor
# keeps the rotor (slip) frequency s*f roughly equal to its rated value s_r*f_rated whatever the
# supply frequency (constant-torque V/f operation), so the bound is written on s*f, not on s.
# f_rated is unknown (50 or 60 Hz grid) -> take the larger, 60 Hz; factor 2 covers 100 %
# overload (slip ~ torque in the linear region of the torque/slip curve).
SLIP_FREQ_OVERLOAD = 2.0
F_RATED_MAX = 60.0  # Hz
# A slip above 0.5 means the motor is near or beyond pull-out / stalled: not "steady running".
SLIP_ABS_MAX = 0.5

# Lines excluded from sideband searches: DC and the supply harmonics k*f for k = 0..3 (2f can
# exist with half-wave asymmetric supply, 3f with saturation / zero sequence). They are masked
# within +- GUARD_BINS frequency bins (1/T Hz each): a Hann main lobe spans exactly +-2 bins
# (first zero of its transform), so a line 2 bins away from a masked one is resolved and reads
# none of its energy. The fundamental itself has been subtracted, so no wider skirt remains.
GUARD_BINS = 2.0
MASKED_HARMONICS = (0.0, 1.0, 2.0, 3.0)

# Noise-floor correction. In the residual spectrum a pure noise bin has a Rayleigh-distributed
# amplitude with median sigma*sqrt(2 ln 2) = 1.177 sigma. The sideband searches take the max
# over ~100 independent bins, whose expected max is sigma*sqrt(2 ln 100) = 3.0 sigma
# = 2.6 x median. Subtracting (3 x median)^2 in power (3.5 sigma, per-bin false-alarm
# probability exp(-3.5^2/2) = 0.2 %) removes the noise-only part of a peak.
FLOOR_FACTOR = 3.0
# Band in which the floor median is taken, as multiples of f: from 0.2 f (above DC drift and
# 1/f noise) to 3.5 f (beyond every sideband search band, before the strong 5th/7th
# harmonic region). Sparse lines in it do not move a median.
FLOOR_BAND = (0.2, 3.5)

# Number of points of every sideband search grid; spacing <= range/511 which is finer than the
# 1/(PAD*T) spectral grid for all ranges used, and a +-NEIGH_PTS lookup closes the gap.
N_GRID = 512
NEIGH_PTS = 2  # +-2 points of the 8x padded grid = +-1/4 bin

# --- Voltage unbalance (three phases only) -------------------------------------------------
# Negative-sequence current I2 = V2 / Z_neg, Z_neg ~ locked-rotor impedance ~ 1/k_lr p.u. with
# k_lr = I_start/I_rated ~ 6 (NEMA design B / IEC N). Positive-sequence current I1 is between
# ~0.35 p.u. (no load, magnetising) and 1 p.u. (full load), so current unbalance
# CUF = I2/I1 = VUF * k_lr / I1_pu  in [6, 17] x VUF.
# The threshold is placed at VUF = 1 % (NEMA MG-1 derating limit) seen at the geometric mean of
# that factor range, sqrt(6*17) ~ 10: CUF_threshold = 10 %. Inherent winding asymmetry of a
# healthy machine is ~1-3 % current unbalance, comfortably below.
CUF_THRESHOLD = 0.10

# --- Static eccentricity ------------------------------------------------------------------
# Mixed eccentricity sidebands f +- f_r (f_r = f(1-s)/P) appear because the permeance
# 1/(g0(1 - d_s cos th - d_d cos(th - w_r t))) has the cross term d_s*d_d; their relative
# amplitude is ~ d_s*d_d/2. Every real rotor has an inherent dynamic eccentricity d_d ~ 5 %
# (bearing clearance / runout). The static-eccentricity alarm is at d_s = 20 % of the air gap
# (twice the usual 10 % manufacturing tolerance), giving 0.2*0.05/2 = 5e-3 -> -46 dB for the
# (L+U) sum; a healthy rotor with d_s ~ 5 % sits at 1.25e-3 = -58 dB.
SE_THRESHOLD_DB = -46.0


def _db(x):
    # 1e-15 (-300 dB) only avoids log(0); any real metric is far above it and the logit clip
    # (+-50 units = +-150 dB around a threshold) is reached first.
    return 20.0 * torch.log10(x.clamp_min(1e-15))


def _to_logit(metric_db, threshold_db):
    return ((metric_db - threshold_db) / DB_PER_LOGIT).clamp(-LOGIT_CLIP, LOGIT_CLIP)


class Net(torch.nn.Module):
    def __init__(self, machine):
        super().__init__()
        self.P = int(machine["P"])  # pole pairs
        self.rated_slip = float(machine["rated_slip"])

    # ------------------------------------------------------------------ shared features
    @staticmethod
    def _dtft(xw, freqs):
        """xw: (B,C,N) windowed signal, freqs: (B,G) Hz -> complex (B,C,G).
        Loop over the G grid points so memory stays O(B*C*N)."""
        n = torch.arange(xw.shape[-1], dtype=xw.dtype, device=xw.device)
        out = []
        for g in range(freqs.shape[1]):
            ph = 2.0 * math.pi * freqs[:, g, None] * n / FS  # (B,N)
            re = (xw * torch.cos(ph)[:, None]).sum(-1)
            im = -(xw * torch.sin(ph)[:, None]).sum(-1)
            out.append(torch.complex(re, im))
        return torch.stack(out, -1)

    def _features(self, x):
        x = x.to(torch.float64)
        x = x - x.mean(dim=-1, keepdim=True)
        B, C, N = x.shape
        T = N / FS
        w = torch.hann_window(N, periodic=False, dtype=x.dtype, device=x.device)
        xw = x * w
        nfft = PAD * N
        df = FS / nfft

        # coarse fundamental: peak of the channel-summed power spectrum in the search band
        spec = torch.fft.rfft(xw, n=nfft).abs() ** 2
        ps = spec.sum(1)
        fr = torch.arange(ps.shape[-1], dtype=x.dtype, device=x.device) * df
        band = (fr >= F_SEARCH_LO) & (fr <= F_SEARCH_HI)
        ps = torch.where(band, ps, torch.zeros_like(ps))
        f0 = ps.argmax(-1).to(x.dtype) * df  # (B,)

        # refine: successive zoom DTFT (21 points, span shrinking 10x each pass) maximising
        # the summed |X(f)|^2. 5 passes from +-df give +-df*1e-5 < 1e-5 Hz, enough to cancel the
        # fundamental to below -90 dB when it is subtracted (residual ~ 2*pi*dF*T/sqrt(3)).
        span = df
        for _ in range(5):
            g = f0[:, None] + span * torch.linspace(-1, 1, 21, dtype=x.dtype, device=x.device)
            pw = (self._dtft(xw, g).abs() ** 2).sum(1)
            f0 = g.gather(1, pw.argmax(-1, keepdim=True)).squeeze(1)
            span = span / 10.0
        f = f0

        # fundamental phasor per channel: windowed projection on cos/sin at f (closed-form
        # 2x2 normal equations, inverted explicitly). x ~ a cos(wt) + b sin(wt).
        n = torch.arange(N, dtype=x.dtype, device=x.device)
        wt = 2.0 * math.pi * f[:, None] * n / FS  # (B,N)
        cs, sn = torch.cos(wt), torch.sin(wt)
        g11 = (w * cs * cs).sum(-1)
        g12 = (w * cs * sn).sum(-1)
        g22 = (w * sn * sn).sum(-1)
        det = g11 * g22 - g12 * g12
        r1 = (x * w * cs[:, None]).sum(-1)  # (B,C)
        r2 = (x * w * sn[:, None]).sum(-1)
        a = (g22[:, None] * r1 - g12[:, None] * r2) / det[:, None]
        b = (g11[:, None] * r2 - g12[:, None] * r1) / det[:, None]
        phasor = torch.complex(a, -b)  # x = Re(phasor * exp(j w t))
        amp1 = phasor.abs().clamp_min(1e-300)  # (B,C)

        # residual (fundamental removed) amplitude spectrum, relative to the fundamental.
        # Normalisation sum(w)/2 makes a sinusoid of amplitude A read A at its peak.
        res = x - a[..., None] * cs[:, None] - b[..., None] * sn[:, None]
        rspec = torch.fft.rfft(res * w, n=nfft).abs() / (w.sum() / 2.0)
        rel = rspec / amp1[..., None]  # (B,C,F) dimensionless -> scale invariant

        lo = (fr[None, :] >= FLOOR_BAND[0] * f[:, None]) & (fr[None, :] <= FLOOR_BAND[1] * f[:, None])
        floor = torch.stack([rel[i][:, lo[i]].median(-1).values for i in range(B)])  # (B,C)

        # slip search bound (shared by every slip-dependent detector)
        s_max = torch.clamp(SLIP_FREQ_OVERLOAD * self.rated_slip * F_RATED_MAX / f, max=SLIP_ABS_MAX)

        return dict(f=f, T=T, N=N, C=C, df=df, rel=rel, floor=floor, phasor=phasor,
                    amp1=amp1, s_max=s_max, P=self.P, rated_slip=self.rated_slip)

    @staticmethod
    def _raw(rel, df, q):
        F = rel.shape[-1]
        idx = torch.round(q / df).long()
        vals = []
        for k in range(-NEIGH_PTS, NEIGH_PTS + 1):
            i = (idx + k).clamp(0, F - 1)
            vals.append(rel.gather(2, i[:, None, :].expand(-1, rel.shape[1], -1)))
        return torch.stack(vals, 0).max(0).values

    def _lookup(self, feats, q):
        """Relative amplitude of a spectral LINE at frequencies q (B,G) -> (B,C,G), and the
        validity mask (B,G).
        - max over +-NEIGH_PTS points of the padded grid (tolerates the search-grid step);
        - peak test: a line is only counted if it is not smaller than the spectrum one bin
          (1/T Hz) on either side. A sinusoid passes (its Hann neighbours are 6 dB lower);
          the skirt of a closer, stronger component (e.g. slow load or supply fluctuations
          modulating the fundamental) decreases monotonically and fails;
        - noise floor removed in power (FLOOR_FACTOR)."""
        rel, df, f, T = feats["rel"], feats["df"], feats["f"], feats["T"]
        v = self._raw(rel, df, q)
        vm = self._raw(rel, df, q - 1.0 / T)
        vp = self._raw(rel, df, q + 1.0 / T)
        v = torch.where(v >= torch.maximum(vm, vp), v, torch.zeros_like(v))
        thr = FLOOR_FACTOR * feats["floor"][..., None]
        v = torch.sqrt((v * v - thr * thr).clamp_min(0.0))
        guard = GUARD_BINS / T
        valid = (q > guard) & (q < FS / 2 - guard)
        for h in MASKED_HARMONICS:
            valid = valid & ((q - h * f[:, None]).abs() > guard)
        return v, valid

    def _pair_sum(self, feats, d):
        """Sum of the lower and upper sideband amplitudes at f -+ d (d: (B,G) Hz), relative to
        the fundamental, averaged over channels -> (B,G). If one side is masked, the other is
        doubled (the two sidebands are taken as equal); if both are masked the result is 0."""
        f = feats["f"][:, None]
        lo, vlo = self._lookup(feats, f - d)
        up, vup = self._lookup(feats, f + d)
        vlo_, vup_ = vlo[:, None, :], vup[:, None, :]
        s = torch.where(vlo_ & vup_, lo + up,
                        torch.where(vlo_, 2 * lo, torch.where(vup_, 2 * up, torch.zeros_like(lo))))
        return s.mean(1)

    # ------------------------------------------------------------------ detectors
    def vu_logit(self, x, feats):
        B = x.shape[0]
        if feats["C"] != 3:
            # one phase carries no sequence information -> detector absent
            return torch.full((B,), LOGIT_ABSENT, dtype=torch.float64, device=x.device)
        ph = feats["phasor"]  # (B,3) phases A,B,C
        a = torch.polar(torch.tensor(1.0, dtype=torch.float64), torch.tensor(2 * math.pi / 3, dtype=torch.float64))
        i1 = (ph[:, 0] + a * ph[:, 1] + a * a * ph[:, 2]) / 3.0  # Fortescue positive sequence
        i2 = (ph[:, 0] + a * a * ph[:, 1] + a * ph[:, 2]) / 3.0  # Fortescue negative sequence
        # phase rotation of the wiring is unknown: the larger sequence is the "positive" one
        cuf = torch.minimum(i1.abs(), i2.abs()) / torch.maximum(i1.abs(), i2.abs()).clamp_min(1e-300)
        return _to_logit(_db(cuf), 20.0 * math.log10(CUF_THRESHOLD))

    def se_logit(self, x, feats):
        # f +- f_r with f_r = f(1-s)/P: seen in any single phase, so it also works with C = 1.
        f, s_max = feats["f"], feats["s_max"]
        s = torch.linspace(0.0, 1.0, N_GRID, dtype=f.dtype, device=f.device)[None, :] * s_max[:, None]
        d = f[:, None] * (1.0 - s) / feats["P"]
        metric = self._pair_sum(feats, d).max(-1).values
        return _to_logit(_db(metric), SE_THRESHOLD_DB)

    # >>> BRB
    def brb_logit(self, x, feats):
        """Broken rotor bars: twice-slip-frequency sidebands (1 -+ 2s) f.

        A broken bar makes the rotor field contain a backward component at slip frequency
        -s f in rotor coordinates, i.e. (1 - 2s) f in the stator; the resulting torque and
        speed ripple at 2 s f creates the upper twin (1 + 2s) f. Bellini et al.: the SUM of the
        two sidebands is independent of inertia and
            (I_L + I_U)/I_f ~ sin(a) / (2P (pi - a)),   a = 2 pi P n_b / R.
        """
        # Threshold on (I_L + I_U)/I_f: one broken bar in a large rotor (R = 60 bars, P = 2,
        # a = 2*pi*2/60 = 0.209) gives sin(a)/(2P(pi-a)) = 0.208/11.7 = 0.0178 -> -35 dB; inter-bar
        # currents in real cages attenuate this by up to ~10 dB, so -45 dB still catches one
        # bar. A healthy cage (casting asymmetry only) is below -50 dB (MCSA severity tables:
        # lower sideband > 54 dB under the fundamental = good rotor; the sum adds at most 6 dB).
        BRB_THRESHOLD_DB = -45.0
        # Smallest usable offset 2sf: the (subtracted) fundamental's Hann main lobe occupies
        # +-2 bins (GUARD_BINS/T Hz). Below it a light-load BRB is not resolvable from the
        # fundamental in a T-second window (Rayleigh-type limit of the window).
        # Second lower bound, from load: the sideband current is carried by the rotor current,
        # which is proportional to load torque, as is the slip (linear part of the torque/slip
        # curve). MCSA rotor tests need roughly >= 1/3 of rated load for the sidebands to stand
        # out of the healthy asymmetry, i.e. slip frequency s*f >= s_r*f_rated/3. The smaller
        # grid frequency, 50 Hz, is used for f_rated so the bound is never too strict. This
        # also keeps the search out of the band where slow load/supply fluctuations (< ~1 Hz)
        # modulate the fundamental.
        BRB_MIN_LOAD_FRACTION = 1.0 / 3.0
        F_RATED_MIN = 50.0  # Hz
        f, T, s_max, P = feats["f"], feats["T"], feats["s_max"], feats["P"]
        d_min = torch.clamp(torch.full_like(f, 2.0 * BRB_MIN_LOAD_FRACTION * feats["rated_slip"] * F_RATED_MIN),
                            min=GUARD_BINS / T)
        # Largest offset: 2 s_max f, but kept below 0.8 x the smallest eccentricity offset
        # f(1 - s_max)/P so the two detectors never read the same line (20 % gap = margin for
        # the slip uncertainty of the eccentricity line), and below 0.5 f (sideband stays
        # above DC by half the fundamental).
        d_max = torch.minimum(2.0 * s_max * f, 0.8 * f * (1.0 - s_max) / P)
        d_max = torch.minimum(d_max, 0.5 * f)
        d_max = torch.maximum(d_max, d_min)
        u = torch.linspace(0.0, 1.0, N_GRID, dtype=f.dtype, device=f.device)[None, :]
        d = d_min[:, None] + u * (d_max - d_min)[:, None]
        metric = self._pair_sum(feats, d).max(-1).values
        return _to_logit(_db(metric), BRB_THRESHOLD_DB)
    # <<< BRB

    # ------------------------------------------------------------------ forward
    def forward(self, x):
        with torch.no_grad():
            feats = self._features(x)
            B = x.shape[0]
            healthy = torch.zeros(B, dtype=torch.float64, device=x.device)
            out = torch.stack([healthy,
                               self.brb_logit(x, feats),
                               self.vu_logit(x, feats),
                               self.se_logit(x, feats)], dim=1)
        return out.to(torch.float32)
