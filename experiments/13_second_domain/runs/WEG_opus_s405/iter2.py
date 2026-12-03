"""Physics-derived (untrained) current-signature classifier for squirrel-cage induction motors.

Logit order: 0 Healthy, 1 rotor-cage fault, 2 VU (supply voltage unbalance), 3 SE (static eccentricity).

Every detector produces a margin in dB above its physical threshold; the Healthy logit is the constant 0,
so a fault class wins only when its indicator exceeds its threshold, and the largest margin wins among
several. See REASONING_v1.md, REASONING_iter1.md and REASONING_iter2.md for the derivations.
"""
import math

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------------------------------------------
# Shared constants (acquisition, spectral estimation, decision scale)
# ---------------------------------------------------------------------------------------------------------------
FS = 3200.0  # Hz, given sampling rate of the acquisition chain.

# Supply-frequency search band. Inverter-fed motors run from ~15 Hz, grid motors at 50/60 Hz. 10 Hz gives a 1/3
# margin below 15 Hz; 75 Hz gives 25 % headroom above 60 Hz (field weakening beyond base speed is rare in MCSA).
F_SUP_LO = 10.0
F_SUP_HI = 75.0

# Kaiser window. Fault lines sit 40-60 dB below the fundamental and only a few Hz from it, so the leakage of the
# fundamental outside its main lobe must stay well under the weakest line we care about (healthy-level lines,
# ~-55 dB) : peak sidelobe level PSL = -70 dB (15 dB below -55 dB, 25 dB below the lowest fault threshold).
# Kaiser-Kuo window design formula for PSL >= 60 dB: beta = 0.12438 (PSL + 6.3)  -> 9.49. Among windows with
# -70 dB sidelobes the Kaiser window has (near-)minimum main-lobe width: first null at sqrt(1 + (beta/pi)^2) bins.
KAISER_PSL_DB = 70.0
KAISER_BETA = 0.12438 * (KAISER_PSL_DB + 6.3)
MAIN_LOBE_BINS = math.sqrt(1.0 + (KAISER_BETA / math.pi) ** 2)  # = 3.18 bins (bin = 1/T Hz)

# Minimum spacing from the fundamental at which a component can be measured: the fundamental's main-lobe half
# width plus half a bin, so the side component's own peak is outside that lobe (leakage there < -70 dB).
RES_BINS = MAIN_LOBE_BINS + 0.5

# Zero-padding factor (>= 8x): the interpolated spectrum is sampled every <= 1/(8T) Hz so that a peak is
# never missed by more than 1/(16T) Hz (scalloping loss of the Kaiser window at that offset < 0.1 dB).
ZP = 8

# Max-pool tolerance when reading a predicted line: +-0.25/T Hz, i.e. a quarter of the Fourier resolution.
# Covers the error of the fundamental estimate (parabolic interpolation, << 0.1/T) and slight frequency wander.
TOL_RES = 0.25

# Margin of a line over the local noise floor (median of the dB spectrum). For Rayleigh-distributed noise
# amplitudes, the expected maximum over M independent bins is sqrt(2 ln M)*sigma while the median is
# 1.18*sigma; for M ~ 100 independent search bins (a few Hz x up to 4 s, both sides) this is
# 20*log10(3.03/1.18) = 8.2 dB. 10 dB keeps noise maxima below the gate with margin.
FLOOR_MARGIN_DB = 10.0
# The 8.2 dB of the argument above (expected Rayleigh maximum over M = 100 bins vs median); FLOOR_MARGIN_DB minus it
# is the 1.8 dB safety margin, reused when the number of searched bins is different.
FLOOR_RAYLEIGH_DB = 20.0 * math.log10(math.sqrt(2.0 * math.log(100.0)) / math.sqrt(2.0 * math.log(2.0)))

# Hann window main-lobe half width (first null) in bins; used for the modulation spectrum of the BRB detector.
HANN_MAIN_LOBE_BINS = 2.0
# Median of |N(0,1)| (= Phi^-1(3/4)): converts the median absolute value of a zero-mean Gaussian to its std.
GAUSS_MAD = 0.6745

# Decision scale: every margin is expressed in units of 6 dB (a factor 2 in amplitude), so logits of different
# detectors are comparable as "number of amplitude doublings above the physical threshold".
DB_PER_LOGIT = 6.0

# Rated slip is quoted at the rated (base) frequency of the motor. Grid motors are 50 or 60 Hz; for an inverter
# under constant V/f the rotor (slip) frequency s*f at a given torque is the same as at base frequency, so the
# largest slip frequency is reached with the 60 Hz base: f2_max = SLIP_SPAN * rated_slip * max(f, 60 Hz).
F_BASE_MAX = 60.0
# Load span: service factor up to 1.15-1.25 and rotor-resistance rise with temperature (~+20 %) give slips up to
# ~1.5x the rated value in steady running. Slip is ~ proportional to torque in the linear region.
SLIP_SPAN = 1.5
# Slip can never exceed the breakdown slip of a normal running motor; 0.5 is a hard physical cap.
SLIP_CAP = 0.5

# Value for a logit that has no physical meaning with one phase: 100 logits = 600 dB below threshold,
# i.e. it can never exceed the Healthy logit 0.
NO_INFO = -100.0

# --- VU detector -------------------------------------------------------------------------------------------------
# Negative-sequence current ratio I2/I1. The negative-sequence impedance of an induction motor is ~ its
# locked-rotor impedance, so I2/I1 ~ VUF * (I_locked/I_1) ~ 6..7 x VUF at rated load (NEMA MG1 14.35 quotes a
# current unbalance of 6-10x the voltage unbalance). NEMA derating starts at VUF = 1 %  ->  I2/I1 = 6 %.
# Inherent winding asymmetry of a healthy motor gives I2/I1 ~ 1-3 %, comfortably below.
VU_THR_DB = 20.0 * math.log10(0.06)  # = -24.4 dB

# --- SE detector -------------------------------------------------------------------------------------------------
# Static eccentricity (offset ds) times the inherent dynamic eccentricity dd (always present, ~10 %) gives a
# permeance term ds*dd*cos(w_r t) that keeps the P pole pairs of the fundamental field, i.e. current lines at
# f +- f_r of relative amplitude ~ ds*dd/2 * (I_mag/I_1). With dd = 0.1, I_mag/I_1 ~ 0.4 (rated) .. 1 (no load):
#   healthy (ds <= 0.10, manufacturing tolerance): -54 .. -46 dB
#   faulty  (ds >= 0.30):                           -44 .. -36 dB
# Threshold at -48 dB: between the two populations, at the upper end of healthy rated-load values with 6 dB
# margin, and 4 dB below the faulty rated-load value.
SE_THR_DB = -48.0


def _window(n, dtype):
    return torch.kaiser_window(n, periodic=True, beta=KAISER_BETA, dtype=dtype)


class Net(nn.Module):
    def __init__(self, machine):
        super().__init__()
        self.P = int(machine["P"])  # pole pairs (nameplate)
        self.rated_slip = float(machine["rated_slip"])  # full-load slip, scale of the search ranges only

    # -----------------------------------------------------------------------------------------------------------
    # Shared feature extraction
    # -----------------------------------------------------------------------------------------------------------
    def features(self, x):
        x = x.to(torch.float64)
        B, C, N = x.shape
        x = x - x.mean(dim=-1, keepdim=True)  # sensor DC offset carries no machine information
        if C >= 3:
            # Clarke/space vector: i = 2/3 (a + alpha b + alpha^2 c). Positive-sequence components appear at
            # +f, negative-sequence at -f; all fault lines considered here are positive-sequence.
            al = complex(math.cos(2 * math.pi / 3), math.sin(2 * math.pi / 3))
            z = (2.0 / 3.0) * (x[:, 0] + al * x[:, 1] + (al ** 2) * x[:, 2])
        else:
            z = x[:, 0].to(torch.complex128)
        T = N / FS
        nfft = 1 << int(math.ceil(math.log2(ZP * N)))
        bin_hz = FS / nfft
        w = _window(N, torch.float64)
        mag = torch.fft.fft(z * w, n=nfft).abs()  # (B, nfft)
        # mag[-k] for every k (mirror spectrum), used if the phase sequence is reversed (C B A rotation).
        mag_m = torch.roll(torch.flip(mag, dims=[-1]), 1, dims=-1)

        klo, khi = int(math.ceil(F_SUP_LO / bin_hz)), int(math.floor(F_SUP_HI / bin_hz))
        pos_pk, pos_k = mag[:, klo:khi + 1].max(dim=-1)
        if C >= 3:
            neg_pk, neg_k = mag_m[:, klo:khi + 1].max(dim=-1)
            flip = neg_pk > pos_pk  # the supply rotates the other way: mirror so that +f is the positive sequence
            mag, mag_m = torch.where(flip[:, None], mag_m, mag), torch.where(flip[:, None], mag, mag_m)
            k0 = torch.where(flip, neg_k, pos_k) + klo
        else:
            k0 = pos_k + klo
            flip = torch.zeros(B, dtype=torch.bool)

        # Parabolic interpolation of the log-magnitude peak (exact for a Gaussian lobe; the Kaiser main lobe is near-Gaussian, error << 0.1 bin).
        idx = torch.arange(B)
        lm = torch.log(mag + 1e-300)
        a, b, c = lm[idx, k0 - 1], lm[idx, k0], lm[idx, k0 + 1]
        den = a - 2 * b + c
        delta = torch.where(den.abs() > 0, 0.5 * (a - c) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
        f0 = (k0.to(torch.float64) + delta) * bin_hz
        # fundamental (positive-sequence) amplitude: the scale reference -> scale invariance. Clamped at the smallest
        # normal float64 order (1e-300) only so that an all-zero window gives finite (Healthy) logits.
        A1 = mag[idx, k0].clamp(min=1e-300)

        # Everything below is in dB relative to the fundamental: invariant to the amplitude unit of x.
        # 1e-15 relative floor = -300 dB, below float64 round-off of the FFT, only avoids log(0).
        rel_db = 20.0 * torch.log10(mag / A1[:, None] + 1e-15)
        tol = max(1, int(round(TOL_RES / T / bin_hz)))
        pooled_db = torch.nn.functional.max_pool1d(rel_db[:, None], 2 * tol + 1, stride=1, padding=tol)[:, 0]

        # Negative-sequence amplitude: line at -f (read in the mirrored spectrum at +f), same tolerance.
        neg = torch.stack([mag_m[i, k0[i] - tol:k0[i] + tol + 1].max() for i in range(B)])
        return {
            "C": C, "N": N, "T": T, "bin_hz": bin_hz, "nfft": nfft,
            "k0": k0, "f0": f0, "flip": flip, "A1": A1, "neg": neg,
            "rel_db": rel_db, "pooled_db": pooled_db, "tol": tol,
            "P": self.P, "rated_slip": self.rated_slip,
        }

    # Shared helpers: read a symmetric pair of lines f0 -+ offset (offsets in zero-padded bins) and the local floor.
    @staticmethod
    def pair_db(feats, i, off):
        k0 = int(feats["k0"][i])
        pdb = feats["pooled_db"][i]
        lo_idx = (k0 - off).clamp(min=0)
        hi_idx = (k0 + off).clamp(max=feats["nfft"] // 2)
        return pdb[lo_idx], pdb[hi_idx]

    @staticmethod
    def floor_db(feats, i):
        """Local noise floor: median of the (unpooled) dB spectrum over 0 < |f - f0| <= f0 (from DC to 2 f0),
        excluding the fundamental's main lobe. The band is many times wider than the few discrete lines in it, so
        the median ignores them and follows the broadband floor around the fundamental (which is coloured: it
        rises towards the fundamental, hence a band tied to f0 rather than the whole 0-1600 Hz)."""
        k0 = int(feats["k0"][i])
        r = feats["rel_db"][i]
        excl = int(math.ceil(RES_BINS / feats["T"] / feats["bin_hz"]))
        lo = r[1:max(2, k0 - excl + 1)]
        hi = r[k0 + excl:2 * k0 + 1]
        return torch.cat([lo, hi]).median()

    def slip_max(self, f):
        # Largest steady-state slip at supply frequency f (see SLIP_SPAN / F_BASE_MAX).
        return min(SLIP_SPAN * self.rated_slip * max(f, F_BASE_MAX) / f, SLIP_CAP)

    # -----------------------------------------------------------------------------------------------------------
    # VU: negative-sequence current (needs three phases)
    # -----------------------------------------------------------------------------------------------------------
    def vu_logit(self, x, feats):
        B = x.shape[0]
        if feats["C"] < 3:
            # One phase: the symmetrical components do not exist, no physical evidence of unbalance.
            return torch.full((B,), NO_INFO, dtype=torch.float64)
        ratio_db = 20.0 * torch.log10(feats["neg"] / feats["A1"] + 1e-15)
        return (ratio_db - VU_THR_DB) / DB_PER_LOGIT

    # -----------------------------------------------------------------------------------------------------------
    # SE: f +- f_r lines (static x inherent dynamic eccentricity). Visible in one phase as well: the lines are
    # amplitude/phase modulation of each phase current at the rotation frequency, no sequence decomposition needed.
    # -----------------------------------------------------------------------------------------------------------
    def se_logit(self, x, feats):
        out = []
        T, bin_hz = feats["T"], feats["bin_hz"]
        res = RES_BINS / T  # Hz, closest measurable distance to any strong line
        for i in range(x.shape[0]):
            f = float(feats["f0"][i])
            smax = self.slip_max(f)
            fr_lo, fr_hi = f * (1.0 - smax) / self.P, f / self.P  # rotation frequency range (load unknown)
            o_lo = max(int(math.floor(fr_lo / bin_hz)), int(math.ceil(res / bin_hz)))
            o_hi = int(math.ceil(fr_hi / bin_hz))
            if o_hi < o_lo:
                out.append(NO_INFO)  # f_r inside the fundamental's main lobe: not resolvable in this window
                continue
            off = torch.arange(o_lo, o_hi + 1)
            L, U = self.pair_db(feats, i, off)
            # Lower line f - f_r must itself be resolvable from DC (matters for P = 1 where f - f_r = s f).
            offf = off.to(torch.float64) * bin_hz
            low_ok = (f - offf) >= res
            # Upper line f + f_r must be resolvable from the supply harmonics k f (k >= 2). For P = 1,
            # f + f_r = (2 - s) f lies only s f from 2 f: with s f below one resolution lobe the line read there is
            # the 2nd harmonic of the supply (single-phase measurement, saturation, supply distortion: -15..-25 dB),
            # not eccentricity. Same rule as the DC check above (distance >= RES_BINS / T).
            fu = f + offf
            up_ok = (fu - torch.round(fu / f) * f).abs() >= res
            # Amplitude modulation gives equal lines on both sides -> average them (dB); if only one is
            # measurable use it alone; if neither, the offset carries no information.
            score = torch.where(low_ok & up_ok, 0.5 * (L + U), torch.where(up_ok, U, L))
            score = torch.where(low_ok | up_ok, score, torch.full_like(score, -300.0))
            s = score.max()
            fl = self.floor_db(feats, i)
            margin = torch.minimum(s - SE_THR_DB, s - (fl + FLOOR_MARGIN_DB))
            out.append(float(margin) / DB_PER_LOGIT)
        return torch.tensor(out, dtype=torch.float64)

    # >>> BRB
    # -----------------------------------------------------------------------------------------------------------
    # Carrier-free sideband spectrum (complex demodulation), used by the BRB detector.
    # -----------------------------------------------------------------------------------------------------------
    @staticmethod
    def _boxcar_period(m, L):
        """Moving average over exactly one supply period L = FS/f0 samples (fractional length handled by linear
        interpolation of the running sum). Its transfer function sin(pi d/f0)/(pi d/f0) has a null at every
        multiple of f0, so after shifting the fundamental to DC it removes the mirror image (-2 f0 for a real phase
        current, the negative sequence for the space vector) and every supply harmonic, whatever their size."""
        n = m.shape[0]
        S = torch.cat([torch.zeros(1, dtype=m.dtype), torch.cumsum(m, 0)])

        def s_at(p):
            i = torch.floor(p).long()
            fr = (p - i.to(p.dtype)).to(m.dtype)
            return S[i] * (1 - fr) + S[torch.clamp(i + 1, max=n)] * fr

        pos = torch.arange(0, int(math.floor(n - L)), dtype=torch.float64)
        return (s_at(pos + L) - s_at(pos)) / L

    def modulation_spectrum(self, x, feats, i):
        """Spectrum of the relative modulation of the fundamental, u(t) = ln|z| + j*phi, where z is the complex
        envelope of the fundamental. A stator line at f0 + d of amplitude a (relative a/A1 << 1) becomes a line at
        +d of amplitude a/A1 in u (ln(1 + e) ~ e): the same relative scale as the raw spectrum (dB re fundamental),
        but the fundamental itself has become an exact zero (mean of ln|z| and of phi removed), so a sideband
        only 2-3 bins away from f0 no longer sits on the fundamental's main lobe."""
        f = float(feats["f0"][i])
        C = feats["C"]
        xi = x[i].to(torch.float64)
        xi = xi - xi.mean(dim=-1, keepdim=True)
        if C >= 3:
            al = complex(math.cos(2 * math.pi / 3), math.sin(2 * math.pi / 3))
            sig = (2.0 / 3.0) * (xi[0] + al * xi[1] + (al ** 2) * xi[2])
            # Same orientation as the spectrum (mirrored if the phase sequence is C-B-A).
            if bool(feats["flip"][i]):
                sig = sig.conj()
        else:
            sig = xi[0].to(torch.complex128)
        N = sig.shape[0]
        t = torch.arange(N, dtype=torch.float64) / FS
        m = sig * torch.exp(-2j * math.pi * f * t)
        L = FS / f
        # Two passes: double null at every multiple of f0 (image sidebands at -2f0 -+ 2sf are attenuated by
        # (2sf/2f0)^2 ~ -70 dB instead of -35 dB). Costs 2 supply periods of the window.
        for _ in range(2):
            m = self._boxcar_period(m, L)
        A = m.abs().clamp(min=1e-300)
        a = torch.log(A)
        a = a - a.mean()  # removes the fundamental amplitude (unit invariance) exactly
        # Phase: per-sample increments (|increment| << pi, no unwrapping ambiguity); removing their mean removes
        # the residual error of the f0 estimate exactly (an average, not a fit), and the cumulative sum of a
        # zero-mean sequence returns to 0 at the end -> no linear phase ramp left.
        dphi = torch.angle(m[1:] * m[:-1].conj())
        dphi = dphi - dphi.mean()
        phi = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(dphi, 0)])
        phi = phi - phi.mean()
        u = torch.complex(a, phi)
        M = u.shape[0]
        Tm = M / FS
        # Hann window: u contains no dominant line (the fundamental is gone), so 31 dB sidelobes decaying at
        # 18 dB/octave are enough, and the main lobe is only +-2 bins (Kaiser-70 dB: +-3.2 bins).
        w = torch.hann_window(M, periodic=True, dtype=torch.float64)
        nfft = 1 << int(math.ceil(math.log2(ZP * M)))
        bin_hz = FS / nfft
        U = torch.fft.fft(u * w, n=nfft) / w.sum()  # a line c*exp(j 2 pi d t) reads |c|
        # Undo the passband droop of the two boxcars, H(d) = sinc(d/f0)^2 (<= 0.5 dB inside the BRB band).
        d = torch.fft.fftfreq(nfft, d=1.0 / FS).to(torch.float64)
        H = torch.sinc(d / f) ** 2
        amp = U.abs() / H.abs().clamp(min=1e-3)
        tol = max(1, int(round(TOL_RES / Tm / bin_hz)))
        pooled = torch.nn.functional.max_pool1d(amp[None, None], 2 * tol + 1, stride=1, padding=tol)[0, 0]
        return {"amp": amp, "pooled": pooled, "T": Tm, "bin_hz": bin_hz, "nfft": nfft, "d": d}

    def brb_logit(self, x, feats):
        """Broken rotor bar(s): twice-slip-frequency sidebands (1 -+ 2s) f, read in the modulation spectrum.

        A cage with n broken bars out of R carries a backward rotating rotor field at slip frequency, which induces
        a stator current at (1 - 2s) f; the resulting torque/speed ripple at 2 s f adds (1 + 2s) f. Works on the
        phase-A current (C = 1) or the space vector (C = 3, both lines are positive-sequence).

        Changes from v1 (see REASONING_iter1.md):
        * lines are read in the carrier-free modulation spectrum: 2sf only has to clear the Hann main lobe of the
          slow drift (2.5 bins) instead of the Kaiser lobe of the fundamental (3.7 bins). With 1 s windows and a
          motor at part load (2sf ~ 2.5-4 Hz at 60 Hz) the v1 detector could not see the line at all;
        * the indicator is the part of the lower sideband that a SYMMETRIC modulation cannot explain. A load-torque
          or supply-amplitude oscillation at frequency fm modulates the fundamental in amplitude and phase, which
          puts lines of (near-)equal size at f -+ fm. The broken-bar backward field is a single lower sideband;
          its upper partner, created through the speed ripple, is weaker (0-10 dB below for usual inertia).
          Splitting the pair into a symmetric part min(|L|,|U|) and an excess gives D = |L| - |U| (linear amplitude).
        """
        # Threshold on the LOWER line: same physical level as v1. One broken bar of R removes ~1/R of the cage MMF;
        # I_lsb/I ~ n/(2R) * I_rotor/I_stator gives -36 .. -43 dB for R = 28 .. 60; healthy cages (casting
        # porosity, ~0.1-0.2 equivalent bar) give <= -50 .. -54 dB. -45 dB catches one bar of 60 with 2 dB margin.
        BRB_THR_DB = -45.0
        # v1 accepted an upper sideband up to 12 dB weaker than the lower (BRB_UPPER_ALLOW_DB); the middle of that
        # range, 6 dB (U/L = 0.5), is the typical ratio for a broken bar. With it, a lower line exactly at the
        # threshold gives D = L (1 - 0.5): the threshold on D is BRB_THR_DB + 20 log10(1 - 0.5) = -51 dB, so the
        # sensitivity to a typical broken bar is that of v1, while a symmetric pair (load/supply oscillation)
        # gives D ~ 0.
        BRB_UPPER_TYP_DB = 6.0
        # v1's allowance: the upper sideband may be up to 12 dB weaker than the lower one (0-10 dB for usual
        # inertias, plus 2 dB) and still confirm it. Used by the near-symmetric path (iter2).
        BRB_UPPER_ALLOW_DB = 12.0
        D_THR_DB = BRB_THR_DB + 20.0 * math.log10(1.0 - 10.0 ** (-BRB_UPPER_TYP_DB / 20.0))

        out = []
        P = feats["P"]
        for i in range(x.shape[0]):
            f = float(feats["f0"][i])
            ms = self.modulation_spectrum(x, feats, i)
            Tm, bin_hz, nfft = ms["T"], ms["bin_hz"], ms["nfft"]
            # Hann main lobe half-width 2 bins + half a bin (same rule as RES_BINS for the raw spectrum): the
            # slow drift of load/supply around DC must not be read as a sideband.
            res = (HANN_MAIN_LOBE_BINS + 0.5) / Tm
            smax = self.slip_max(f)
            df_hi = 2.0 * smax * f
            # Keep away from the rotation-frequency lines f -+ f_r (eccentricity, load) as in v1, using the raw
            # spectrum's resolution (those lines are measured there).
            fr_min = f * (1.0 - smax) / P
            df_hi = min(df_hi, fr_min - RES_BINS / feats["T"])
            o_lo = int(math.ceil(res / bin_hz))
            o_hi = int(math.floor(df_hi / bin_hz))
            if o_hi < o_lo:
                out.append(NO_INFO)  # slip sidebands not resolvable with this window length / speed range
                continue
            off = torch.arange(o_lo, o_hi + 1)
            pl = ms["pooled"]
            Lw, Uw = pl[(-off) % nfft], pl[off]  # lower (f - 2sf) and upper (f + 2sf) sideband amplitudes
            D = (Lw - Uw).clamp(min=1e-15)
            s = 20.0 * torch.log10(D.max())
            # Floor of the asymmetry statistic: median of |(|L| - |U|)| over all offsets res <= d <= f0/2 (many
            # times wider than the few discrete lines in it, so the median follows the broadband modulation noise
            # of this drive/load, ignoring the lines). D is an asymmetry, so it is compared with the asymmetry of the
            # noise, not with its level: symmetric modulation noise (load/supply fluctuations) does not raise it.
            amp = ms["amp"]
            offw = torch.arange(o_lo, int(math.floor(0.5 * f / bin_hz)) + 1)
            fl = 20.0 * torch.log10((amp[(-offw) % nfft] - amp[offw]).abs().median() + 1e-15)
            # Gate over that floor for the largest of M independent offsets searched. If |L| - |U| is noise it is
            # ~ zero-mean Gaussian with std s: median of its absolute value 0.6745 s (MAD constant), expected maximum
            # of M samples sqrt(2 ln M) s. Plus the same 1.8 dB safety used in v1 (v1: Rayleigh, M ~ 100 bins:
            # 8.2 + 1.8 = 10 dB). M = width of the searched band in Fourier bins (1/T).
            M_ind = max(2.0, (o_hi - o_lo + 1) * bin_hz * Tm)
            gate = 20.0 * math.log10(math.sqrt(2.0 * math.log(M_ind)) / GAUSS_MAD) \
                + (FLOOR_MARGIN_DB - FLOOR_RAYLEIGH_DB)
            margin_asym = torch.minimum(s - D_THR_DB, s - (fl + gate))

            # >>> iter2: near-symmetric path (restores v1's sensitivity to low-inertia broken bars).
            # The asymmetry D above is blind when the speed ripple makes the upper sideband almost as large as the
            # lower one (low inertia: U/L -> 1). For U/L = 0.8 a -40 dB broken bar gives D = -54 dB < D_THR_DB and
            # was missed by iter1, while v1 detected it. Such a pair cannot be told from a load oscillation by its
            # shape, so it is accepted only on the v1 criteria, which do not depend on the asymmetry:
            #  * the lower line is above the physical one-bar level BRB_THR_DB (-45 dB, unchanged from v1);
            #  * it is at least as strong as the upper one (|L| >= |U|): the upper sideband of a broken bar is
            #    generated from the lower one through the speed ripple and is attenuated by the inertia, so it is
            #    never the larger of the two; a pair whose upper line dominates is not a cage fault;
            #  * the upper one confirms it within v1's 12 dB allowance (score min(L, U + 12 dB), as in v1);
            #  * it stands FLOOR_MARGIN_DB (v1's fixed 10 dB, NOT reduced for a narrow search band) above the
            #    level floor of the modulation spectrum. With no asymmetry evidence the line must rise above the
            #    broadband load/supply modulation of the drive by the full v1 margin, whatever the search width:
            #    on a rig with strong modulation noise (floor ~ -45 dB) a symmetric pair must exceed -35 dB.
            # Level floor: median of the modulation amplitude over both sides, res <= |d| <= f0/2 (the same band
            # as the asymmetry floor; the median ignores the few discrete lines in it).
            Ld = 20.0 * torch.log10(Lw.clamp(min=1e-15))
            Ud = 20.0 * torch.log10(Uw.clamp(min=1e-15))
            sym = torch.minimum(Ld, Ud + BRB_UPPER_ALLOW_DB)
            sym = torch.where(Lw >= Uw, sym, torch.full_like(sym, -300.0))
            s_sym = sym.max()
            fl_lvl = 20.0 * torch.log10(torch.cat([amp[(-offw) % nfft], amp[offw]]).median() + 1e-15)
            margin_sym = torch.minimum(s_sym - BRB_THR_DB, s_sym - (fl_lvl + FLOOR_MARGIN_DB))
            # Either kind of evidence is enough: a broken bar shows one or the other depending on inertia.
            margin = torch.maximum(margin_asym, margin_sym)
            # <<< iter2
            out.append(float(margin) / DB_PER_LOGIT)
        return torch.tensor(out, dtype=torch.float64)
    # <<< BRB

    def forward(self, x):
        with torch.no_grad():
            feats = self.features(x)
            B = x.shape[0]
            healthy = torch.zeros(B, dtype=torch.float64)  # reference: a fault wins only above its threshold
            l1 = self.brb_logit(x, feats)
            l2 = self.vu_logit(x, feats)
            l3 = self.se_logit(x, feats)
            return torch.stack([healthy, l1, l2, l3], dim=1).to(torch.float32)
