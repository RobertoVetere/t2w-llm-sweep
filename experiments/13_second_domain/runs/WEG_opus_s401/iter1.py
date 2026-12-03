"""Physics-derived (untrained) current-signature classifier for squirrel-cage induction motors.

Logit order: 0 Healthy, 1 rotor-cage fault, 2 VU (supply voltage unbalance), 3 SE (static eccentricity).

Every detector produces a margin in dB above its physical threshold; the Healthy logit is the constant 0,
so a fault class wins only when its indicator exceeds its threshold, and the largest margin wins among
several. See REASONING_v1.md for the derivations and REASONING_iter1.md for the iter1 changes (SE: exclusion of
supply-harmonic collisions; BRB: fundamental-subtracted Hann spectrum, (L+U)/2 pair score, local floor and a
noise gate derived from the Rayleigh noise model). Changed places are tagged [iter1].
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
            "k0": k0, "f0": f0, "A1": A1, "neg": neg, "z": z,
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
            off_hz = off.to(torch.float64) * bin_hz
            low_ok = (f - off_hz) >= res
            # [iter1] Upper line f + f_r must be resolvable from the supply harmonics k f (k >= 2), present in every
            # motor (saturation, supply distortion) and unrelated to eccentricity. For P = 1, f + f_r = 2f - s f
            # sits only s f below the 2nd harmonic: when s f < RES_BINS / T it lies inside the harmonic's main lobe
            # and the 2nd harmonic itself was read as an eccentricity line (WEG 2-pole, 1 s: all windows -> SE).
            # Same resolution criterion as used against the fundamental. For P >= 2 (f + f_r <= ~1.5 f) inactive.
            up = f + off_hz
            keep = (up - torch.round(up / f) * f).abs() >= res
            if not bool(keep.any()):
                out.append(NO_INFO)  # every candidate f + f_r collides with a supply harmonic in this window
                continue
            off, low_ok, L, U = off[keep], low_ok[keep], L[keep], U[keep]
            # Amplitude modulation gives equal lines on both sides -> average them (dB); if the lower one is
            # not measurable use the upper alone.
            score = torch.where(low_ok, 0.5 * (L + U), U)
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
        # [iter1] The upper sideband is created by the speed ripple, so its size depends on inertia: for typical
        # drives it is 0-10 dB below the lower one. The score is now the pair level (L + U)/2 in dB (geometric
        # mean of the two amplitudes): a real BRB always produces BOTH lines, noise rarely puts two independent
        # peaks at the same offset, so averaging the pair halves the dB scatter of the noise. With the middle of
        # the 0-10 dB range (U = L - 5 dB) the lower-line threshold maps to a pair threshold of -45 - 5/2 dB.
        BRB_UPPER_DEFICIT_DB = 5.0
        BRB_PAIR_THR_DB = BRB_THR_DB - 0.5 * BRB_UPPER_DEFICIT_DB  # = -47.5 dB
        # [iter1] Spectral estimate on the residual (fundamental subtracted): Hann window, main-lobe half width
        # 2 bins; the sideband search starts half a bin beyond it, 2.5 / T Hz, instead of RES_BINS / T = 3.68 / T
        # Hz. With the carrier removed, the fundamental's own lobe no longer masks lines at 2.5..3.7 / T Hz, the
        # range where 2 s f falls for a 2-pole machine at half load observed for 1 s (s f ~ 1.3 Hz at 60 Hz).
        HANN_RES_BINS = 2.5
        # [iter1] Upper-line tolerance: +-1 / T Hz (one Fourier resolution). The slip, hence 2 s f, wanders with
        # the load within the window and the Hann lobe of each line is +-2/T wide, so the two lines of a pair are
        # only known to share their offset within one resolution cell.
        PAIR_TOL_RES = 1.0
        # [iter1] False-alarm probability per window for the noise gate. The detector is run on every start-up; a
        # 5 % per-window false-alarm rate is the usual significance level and a persistent fault reappears in
        # every window while noise peaks do not.
        P_FA = 0.05

        out = []
        T, nfft = feats["T"], feats["nfft"]
        bin_hz = FS / nfft
        res_h = HANN_RES_BINS / T
        P = feats["P"]
        N = feats["N"]
        z = feats["z"]
        t = torch.arange(N, dtype=torch.float64) / FS
        wh = torch.hann_window(N, periodic=True, dtype=torch.float64)
        for i in range(x.shape[0]):
            f = float(feats["f0"][i])
            # Residual: subtract the fundamental phasor c e^{j 2 pi f t}, c = Kaiser-windowed DTFT at the
            # interpolated f0 divided by sum(w) (the amplitude estimate of a complex exponential; for a real phase
            # current the conjugate line at -f is 2 f away and leaks < -100 dB into the search band).
            ph = torch.exp(2j * math.pi * f * t)
            wk = _window(N, torch.float64)
            c = (z[i] * wk * ph.conj()).sum() / wk.sum()
            r = z[i] - c * ph
            ref = (z[i] * wh * ph.conj()).sum().abs().clamp(min=1e-300)  # Hann amplitude of the fundamental
            R = torch.fft.fft(r * wh, n=nfft).abs()
            rdb = 20.0 * torch.log10(R / ref + 1e-15)  # dB relative to the fundamental, unit-free
            kf = f / bin_hz  # fractional bin of f0

            smax = self.slip_max(f)
            # Sideband offset 2 s f, with the slip frequency s f bounded by SLIP_SPAN * rated_slip * max(f, 60 Hz).
            df_hi = 2.0 * smax * f
            # Keep away from the rotation-frequency lines f -+ f_r (eccentricity, load): stop one resolution lobe
            # below the smallest possible f_r. Only matters for many poles at low supply frequency.
            fr_min = f * (1.0 - smax) / P
            df_hi = min(df_hi, fr_min - res_h)
            if df_hi < res_h:
                out.append(NO_INFO)  # slip sidebands not resolvable with this window length / speed range
                continue
            # Offsets on the zero-padded grid, every bin_hz from res_h to df_hi.
            D = torch.arange(int(math.ceil(res_h / bin_hz)), int(math.floor(df_hi / bin_hz)) + 1,
                             dtype=torch.float64) * bin_hz
            tolL = max(1, int(round(TOL_RES / T / bin_hz)))
            tolU = max(1, int(round(PAIR_TOL_RES / T / bin_hz)))
            pL = torch.nn.functional.max_pool1d(rdb[None, None], 2 * tolL + 1, stride=1, padding=tolL)[0, 0]
            pU = torch.nn.functional.max_pool1d(rdb[None, None], 2 * tolU + 1, stride=1, padding=tolU)[0, 0]
            kL = torch.round(kf - D / bin_hz).long().clamp(min=0)
            kU = torch.round(kf + D / bin_hz).long().clamp(max=nfft // 2)
            pair = 0.5 * (pL[kL] + pU[kU])
            s = pair.max()

            # Local floor: median of the residual dB spectrum over res_h <= |f' - f| <= min(4 df_hi, f/2). The
            # skirt around the fundamental (load-torque noise modulating the current) is coloured, so the floor
            # is read next to the search band, over a band 4x wider than it: the 2-4 BRB lines (1 -+ 2ks) f in it
            # fill well under half of its bins and do not move the median. f/2 keeps it clear of DC and 2f.
            bw = min(4.0 * df_hi, 0.5 * f)
            fo = (torch.arange(nfft, dtype=torch.float64) - kf) * bin_hz
            fo = torch.where(fo > FS / 2, fo - FS, fo)  # signed offset from f on the (circular) FFT grid
            band = (fo.abs() >= res_h) & (fo.abs() <= bw)
            fl = rdb[band].median()

            # Noise gate from the noise model, not from these cases. Noise amplitudes per bin are Rayleigh:
            # E = |X|^2 / (2 sigma^2) ~ Exp(1), median ln 2. A pair level x dB above the median floor means
            # E_L E_U > (ln 2)^2 10^(x/5), and for two independent Exp(1) P(E_L E_U > q) = 2 sqrt(q) K1(2 sqrt(q)).
            # The search tries M = (df_hi - res_h) T independent lower positions, each paired with the max over
            # the +-1/T upper window = 3 Fourier bins -> M_eff = 3 M trials; Bonferroni: per-trial p = P_FA/M_eff.
            # (Check, separate script, white noise + sinusoid, 300 runs: 95th percentile 7.0 dB at T = 1 s and
            # 8.0 dB at 4 s; this formula gives 7.1 and 7.9 dB.)
            M_eff = max(1.0, 3.0 * (df_hi - res_h) * T)
            gate = self.pair_gate_db(P_FA / M_eff)
            margin = torch.minimum(s - BRB_PAIR_THR_DB, s - (fl + gate))
            out.append(float(margin) / DB_PER_LOGIT)
        return torch.tensor(out, dtype=torch.float64)

    @staticmethod
    def pair_gate_db(p):
        """x such that P(average of two independent Rayleigh dB levels > median + x) = p (see brb_logit).
        y K1(y) (y = 2 sqrt(q)) decreases monotonically from 1 to 0, so a bisection on y finds the root."""
        lo, hi = 1e-6, 200.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            v = mid * float(torch.special.modified_bessel_k1(torch.tensor(mid, dtype=torch.float64)))
            lo, hi = (mid, hi) if v > p else (lo, mid)
        q = (0.5 * lo) ** 2
        return 5.0 * math.log10(q / math.log(2.0) ** 2)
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
