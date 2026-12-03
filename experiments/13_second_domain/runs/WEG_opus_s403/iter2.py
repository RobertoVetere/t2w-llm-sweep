"""Physics-derived (untrained) current-signature classifier for squirrel-cage induction motors.

Logit order: 0 Healthy, 1 rotor-cage fault, 2 VU (supply voltage unbalance), 3 SE (static eccentricity).

Every detector produces a margin in dB above its physical threshold; the Healthy logit is the constant 0,
so a fault class wins only when its indicator exceeds its threshold, and the largest margin wins among
several. See REASONING_v1.md for the derivations REASONING_iter1.md and REASONING_iter2.md for the later changes.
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

# Decision scale: every margin is expressed in units of 6 dB (a factor 2 in amplitude), so logits of different
# detectors are comparable as "number of amplitude doublings above the physical threshold".
DB_PER_LOGIT = 6.0

# Rated slip is quoted at the rated (base) frequency of the motor. Grid motors are 50 or 60 Hz; for an inverter
# under constant V/f the rotor (slip) frequency s*f at a given torque is the same as at base frequency, so the
# largest slip frequency is reached with the 60 Hz base: f2_max = SLIP_SPAN * rated_slip * max(f, 60 Hz).
F_BASE_MAX = 60.0
# Load span: service factor up to 1.15-1.25 and rotor-resistance rise with temperature (~+20 %) give slips up to
# ~1.5x the rated value in steady running. Slip is ~ proportional to torque in the linear region.
# iter1: on top of that, the nameplate slip itself is only guaranteed to +-20 % (NEMA MG1 12.47 / IEC 60034-1
# tolerance on rated slip, largest for small motors), so the true full-load slip can be 1.2x the quoted value:
# SLIP_SPAN = 1.5 * 1.2 = 1.8. (Seen on the WEG 1 hp: the slip-frequency line f - f_r sits at 3.0-3.8 Hz, i.e.
# s = 0.05-0.063 = 1.2-1.5x the nameplate 0.042, so the old 1.5x span put the BRB line of a heavily loaded
# window right on the edge of the search band.)
SLIP_SPAN = 1.5 * 1.2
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
            "k0": k0, "f0": f0, "A1": A1, "neg": neg,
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

    @staticmethod
    def harmonic_clear(fl, f, res, C):
        """True where the frequency fl (Hz, tensor) is at least one resolution `res` away from every supply
        harmonic k*f (k = 0, 1, 2, ...). Harmonics of the supply (and DC, k = 0) are present in every real current
        (supply distortion, saturation, sensor offset; on the WEG phase A the 2f line is only -16..-22 dB) and each
        carries a main lobe of half width MAIN_LOBE_BINS/T: inside it the spectrum is that harmonic's own lobe and
        no fault line can be read. Same argument as RES_BINS for the fundamental, applied to all its harmonics.

        Three-phase space vector (C >= 3): for a balanced set the k-th harmonic is positive-sequence only for
        k = 1 (mod 3) and lands at +k f; k = 2 (mod 3) is negative-sequence (lands at -k f, not on the +f side
        searched here) and k = 0 (mod 3) is zero-sequence (cancels in the Clarke transform). So only k = 0 (DC
        residue) and k = 1 (mod 3) are excluded there; this keeps the v1 behaviour on three-phase motors, where the
        upper line 2f - s f of a 2-pole machine is clean. Phase A alone (C = 1): every harmonic is excluded."""
        k = torch.round(fl / f)
        clear = (fl - k * f).abs() >= res
        if C >= 3:
            # Nearest harmonic is harmless if it is not positive-sequence: re-test against the nearest k = 0 or
            # k = 1 (mod 3) harmonic only (the excluded set is {0} U {1, 4, 7, ...}).
            kk = torch.arange(0, int(float(fl.max()) / f) + 3, dtype=torch.float64)
            kk = kk[(kk == 0) | (torch.remainder(kk, 3) == 1)]
            clear = ((fl[:, None] - kk[None, :] * f).abs() >= res).all(dim=1)
        return clear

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
            # iter1: each line f -+ f_r must be resolvable from every supply harmonic k f, not only the lower one
            # from DC. For P = 1, f + f_r = 2f - s f lies only s f from the 2f harmonic, exactly as f - f_r = s f
            # lies s f from DC; v1 read the upper line alone there and at light load it was simply the 2f
            # harmonic (-16..-22 dB on the WEG), which fired SE on every window.
            offz = off.to(torch.float64) * bin_hz
            low_ok = self.harmonic_clear(f - offz, f, res, feats["C"])
            up_ok = self.harmonic_clear(f + offz, f, res, feats["C"])
            # Amplitude modulation gives equal lines on both sides -> average them (dB); if only one is
            # measurable use it alone; if neither, this f_r cannot be tested.
            score = torch.where(low_ok & up_ok, 0.5 * (L + U),
                                torch.where(up_ok, U, torch.where(low_ok, L, torch.full_like(U, -1e9))))
            if not bool((low_ok | up_ok).any()):
                out.append(NO_INFO)  # no rotation-frequency line resolvable from the supply harmonics
                continue
            s = score.max()
            fl = self.floor_db(feats, i)
            margin = torch.minimum(s - SE_THR_DB, s - (fl + FLOOR_MARGIN_DB))
            out.append(float(margin) / DB_PER_LOGIT)
        return torch.tensor(out, dtype=torch.float64)

    # >>> BRB
    def brb_logit(self, x, feats):
        """Broken rotor bar(s): twice-slip-frequency sidebands (1 -+ 2s) f.

        A cage with n broken bars out of R carries a backward rotating rotor field at slip frequency, which induces
        a stator current at (1 - 2s) f; the resulting torque/speed ripple at 2 s f adds (1 + 2s) f. Works on the
        phase-A spectrum (C = 1) or the space-vector spectrum (C = 3, both lines are positive-sequence).
        """
        # Lower-sideband threshold. One broken bar of R removes a current 1/R of the cage MMF -> backward field
        # ~ n/R of the forward one; roughly half appears at (1-2s)f (the other half moves to (1+2s)f through the
        # speed ripple): I_lsb/I ~ n/(2R) * I_rotor/I_stator. One bar, R = 28 .. 60, I_r/I_s ~ 0.85 at rated:
        # -36 .. -43 dB. Healthy cages (casting porosity, bar resistance spread ~ an equivalent 0.1-0.2 bar) give
        # <= -50 .. -54 dB; the usual severity tables put "healthy" at >= 54 dB down and "cracked bar/high-resistance
        # joint" at 42-48 dB down. -45 dB catches one bar in a 60-bar rotor with 2 dB margin and sits 5-9 dB above
        # healthy cages.
        BRB_THR_DB = -45.0
        # iter2: the upper sideband (1 + 2s) f is NOT required any more. It exists only through the speed ripple at
        # 2 s f, whose size is set by the drive inertia: the 2 s f torque ripple T_r gives a speed ripple
        # T_r / (2 s w J), so the upper line scales ~ 1/J while the SUM of the two sidebands is inertia-independent
        # (Bellini et al., IEEE TIA 2001). In the high-inertia limit (motor coupled to an alternator / flywheel)
        # the upper line tends to zero and the whole backward-field current stays in the lower line. Hence no
        # fixed "upper no weaker than lower - X dB" rule is physical: v1's X = 12 dB was arbitrary (on the WEG BRB
        # window the upper line is 12.0 dB under the lower one, exactly on that edge). The lower sideband alone is
        # also what the standard MCSA severity tables grade ("dB down" of (1 - 2s) f). Protection against noise
        # spikes is kept by the Rayleigh floor gate (FLOOR_MARGIN_DB) and the absolute threshold; for P = 1 with one
        # phase the only other line that can sit at (1 - 2s) f is the second-order eccentricity line f - 2 f_r,
        # whose permeance term is ~ dd^2/2 (dd ~ 0.1 inherent dynamic eccentricity) times I_mag/I_1 (0.4..1):
        # -52 .. -46 dB, i.e. below the -45 dB threshold even at no load (and independent of the static offset).

        out = []
        T, bin_hz = feats["T"], feats["bin_hz"]
        res = RES_BINS / T
        P = feats["P"]
        for i in range(x.shape[0]):
            f = float(feats["f0"][i])
            smax = self.slip_max(f)
            # Sideband offset 2 s f, with the slip frequency s f bounded by SLIP_SPAN * rated_slip * max(f, 60 Hz).
            df_hi = 2.0 * smax * f
            # Keep away from the rotation-frequency lines f -+ f_r (eccentricity, load): stop one resolution lobe
            # below the smallest possible f_r. Only matters for many poles at low supply frequency.
            fr_min = f * (1.0 - smax) / P
            df_hi = min(df_hi, fr_min - res)
            o_lo = int(math.ceil(res / bin_hz))  # 2 s f must clear the fundamental's main lobe (RES_BINS / T)
            o_hi = int(math.floor(df_hi / bin_hz))
            if o_hi < o_lo:
                out.append(NO_INFO)  # slip sidebands not resolvable with this window length / speed range
                continue
            off = torch.arange(o_lo, o_hi + 1)
            # iter1: the sideband read must also be clear of the supply harmonics (DC, 2f, ...). Only binding for
            # very large 2 s f (low supply frequency, high slip); keeps the detector from reading a harmonic lobe.
            offz = off.to(torch.float64) * bin_hz
            # iter2: only the lower line is read, so only it needs harmonic clearance.
            ok = self.harmonic_clear(f - offz, f, res, feats["C"])
            if not bool(ok.any()):
                out.append(NO_INFO)
                continue
            off = off[ok]
            L, _ = self.pair_db(feats, i, off)
            score = L  # iter2: lower sideband alone (see the inertia argument above)
            s = score.max()
            fl = self.floor_db(feats, i)
            margin = torch.minimum(s - BRB_THR_DB, s - (fl + FLOOR_MARGIN_DB))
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
