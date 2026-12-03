"""
iter1.py - VT alarm verification network written from physiology (no training, no data).
Iteration 1 over icu_v1: adds a "rhythm already recovered at onset" term (section 6), see REASONING_iter1.md.

Input  x: (B, 4, N) at 250 Hz, N in [1250, 4000], window ends at the alarm onset.
         ch0 primary ECG (mV), ch1 secondary ECG (mV), ch2 PPG (a.u.), ch3 ABP (mmHg).
         A channel that is all zeros is "not available".
Output logits (B, 2) = [false alarm, true VT]; VT confirmed when logit[:,1] > logit[:,0].

Structure (every block is a fixed-weight torch layer; see REASONING_v1.md):
  1. Fixed FIR filter bank (Conv1d): baseline removal + low-pass, separate for ECG and pulse channels.
  2. Sliding 3-s analysis windows aligned to the alarm onset (unfold).
  3. Per-window, gain-free features:
       - normalised autocorrelation (FFT) -> strength of a fast rhythm (100-300 bpm) and of a slow one;
       - Rice mean frequency of the ECG -> equivalent QRS width (wide = ventricular origin);
       - robust amplitude relative to the patient's own record (pulse collapse, lead-off);
       - rail-clipping fraction (saturation).
  4. Soft logical units (sigmoids with physiological thresholds) combined linearly into a
     log-odds score per window; the alarm logit is the maximum over the windows near the onset.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 250.0  # Hz, sampling rate given by the interface


def _sig(x, centre, width):
    """Soft threshold: 0.5 at `centre`, 0.12/0.88 at +-2*width (logistic)."""
    return torch.sigmoid((x - centre) / width)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        fs = FS

        # ---------------- 1. filter bank ----------------
        # Baseline removal: subtract a 1-s moving average, applied twice. The moving-average response
        # has its first zero at 1/T = 1 Hz, so (1 - MA)^2 passes >= 1 Hz (ventricular rates >= 60 bpm,
        # QRS energy) almost unchanged and attenuates respiration/movement baseline (0.1-0.5 Hz) by
        # (1 - sinc)^2 ~ 0.02-0.13.
        self.ma_len = int(round(1.0 * fs))  # 250 samples = 1 s
        self.register_buffer("ma_kernel", torch.full((1, 1, self.ma_len), 1.0 / self.ma_len))

        # Low-pass, Hamming-windowed sinc, 101 taps (0.4 s). Transition width ~3.3*fs/101 = 8 Hz.
        #  ECG: cutoff 35 Hz. QRS energy is essentially below 30-35 Hz (classic monitoring bandwidth
        #       0.5-40 Hz); 35 + 8 Hz transition puts mains 50/60 Hz in the stop band.
        #  Pulse (PPG/ABP): cutoff 8 Hz. A pulse wave at <= 300 bpm has its first ~2 harmonics below
        #       10 Hz; everything above is noise or transducer ringing.
        self.register_buffer("lp_ecg", self._sinc_lowpass(35.0, 101, fs))
        self.register_buffer("lp_pulse", self._sinc_lowpass(8.0, 101, fs))

        # ---------------- 2. windows ----------------
        # 3-s analysis window: VT is defined as >= 5 ventricular beats at > 100 bpm. At 100 bpm 5 beats
        # last 5*0.6 = 3 s, at 150 bpm 2 s, so a 3-s window holds the shortest qualifying run and at
        # least two cycles of the slowest rhythm we need to recognise (40 bpm -> 1.5 s lag).
        self.win = int(round(3.0 * fs))      # 750 samples
        # Step 0.5 s: shorter than half the shortest qualifying run (2 s), so a run is always fully
        # inside some window.
        self.step = int(round(0.5 * fs))     # 125 samples
        # Decision windows: those ending in the last 4 s before the alarm onset. A monitor needs
        # ~5 beats (2-3 s) plus its confirmation delay (a few s) to raise the alarm, so the episode that
        # triggered it lies in the last ~7 s (4 s of window ends + 3 s window length).
        self.n_decision = int(round(4.0 / 0.5)) + 1  # 9 windows (ends at 0, 0.5, ..., 4 s before onset)

        # ---------------- 3. autocorrelation lag ranges ----------------
        # Fast rhythm: 100-300 bpm -> period 0.2-0.6 s (VT definition: > 100 bpm; above ~300 bpm the
        # rhythm is flutter/fibrillation, not counted as VT here).
        self.lag_fast = (int(round(0.2 * fs)), int(round(0.6 * fs)))   # 50 .. 150 samples
        # Slow rhythm: 40-100 bpm -> period 0.6-1.5 s.
        self.lag_slow = (int(round(0.6 * fs)), int(round(1.5 * fs)))   # 150 .. 375 samples
        # A local maximum of the autocorrelation is a peak over +-12 ms (kernel 7 samples): narrower
        # than any physiological RR variability, wider than sample-level ripple.
        self.peak_kernel = 7

        # ---------------- 4. soft-logic thresholds ----------------
        # Rhythm regularity: a periodic signal with beat-to-beat amplitude/shape similarity rho has a
        # normalised autocorrelation ~rho at its period. Monomorphic VT complexes are nearly identical
        # (rho > 0.7); polymorphic VT and irregular artefact give rho < 0.3. Centre 0.45, width 0.08.
        self.acf_c, self.acf_w = 0.45, 0.08
        # "No fast periodicity" threshold for slow rhythms: centre 0.3 (below the regular-rhythm
        # threshold minus 2 widths, i.e. clearly not regular in the fast range).
        self.nofast_c, self.nofast_w = 0.30, 0.08

        # Wide complex. A QRS is a biphasic deflection (depolarisation front approaching then leaving
        # the electrode), modelled as the derivative of a Gaussian with std s. Its power spectrum is
        # ~w^2 exp(-w^2 s^2), whose Rice mean frequency is f_m = sqrt(3/2) / (2*pi*s). The visible
        # duration of that wave is ~6 s (lobes at +-s, each ~3 s wide), so for QRS duration D:
        #   f_m = 6*sqrt(1.5) / (2*pi*D) = 1.17 / D.
        # Clinical wide-QRS limit D = 120 ms -> f_m = 9.7 Hz. Narrow QRS (80-100 ms) -> 11.7-14.6 Hz;
        # ventricular complexes (140-200 ms) -> 5.8-8.4 Hz; a 300-bpm sine-wave VT -> ~5 Hz.
        # P and T waves only lower f_m of a narrow-QRS rhythm a little because their slopes are
        # ~10x smaller than QRS slopes.
        self.qrs_wide_s = 0.120
        self.fm_k = 6.0 * math.sqrt(1.5) / (2.0 * math.pi)                # 1.17 (Hz * s)
        self.fm_wide = self.fm_k / self.qrs_wide_s                         # 9.7 Hz
        # Soft-threshold width: df_m/dD = 1.17/D^2 = 81 Hz/s at 120 ms, so +-15 ms of QRS duration
        # (the inter-observer uncertainty of QRS width) is +-1.2 Hz.
        self.fm_w = self.fm_k / self.qrs_wide_s ** 2 * 0.015               # 1.2 Hz

        # ECG signal quality
        # EMG / high-frequency noise: the narrowest adult QRS (~65 ms) has f_m = 1.17/0.065 = 18 Hz;
        # a lead whose mean frequency is higher than any cardiac wave can produce is dominated by
        # noise (white noise in the 1-35 Hz band has f_m = 35/sqrt(3) = 20 Hz).
        self.fm_noise_c = self.fm_k / 0.065                                # 18 Hz
        self.fm_noise_w = 1.5                                              # ~ +-5 ms of QRS duration
        # Lead-off / flat: window amplitude < 10 % of the record's typical amplitude. A real QRS
        # never shrinks 10-fold in seconds (VT complexes are usually *larger* than sinus ones).
        self.flat_c, self.flat_w = 0.10, 0.03
        # Saturation: > 5 % of samples (>= 150 ms in a 3-s window) at the window's rail. A smooth
        # cardiac wave touches its extreme for 1-3 samples (< 0.5 %).
        self.sat_c, self.sat_w = 0.05, 0.01
        self.sat_tol = 0.002  # "at the rail" = within 0.2 % of the window range (ADC flat-top)
        # Absurd amplitude jump: > 8x the record's typical amplitude in 3 s is movement/electrode
        # artefact (VT raises the ECG amplitude by ~1.5-3x at most).
        self.jump_c, self.jump_w = 8.0, 1.5

        # Pulse channels
        # Pulse "preserved": amplitude >= 50 % of the record's typical pulse. Stroke volume falls when
        # diastolic filling time shrinks; at VT rates (> ~150 bpm, loss of AV synchrony) pulse pressure
        # typically falls by more than half.
        self.pulse_keep_c, self.pulse_keep_w = 0.50, 0.10
        # Pulse "collapsed": < 35 % of the typical amplitude (haemodynamically unstable/pulseless VT).
        self.pulse_drop_c, self.pulse_drop_w = 0.35, 0.08
        # Regular slow pulse: needs the regularity threshold slightly higher (0.55) because a
        # pulse wave is smooth and its autocorrelation is broad, so noise inflates it less than ECG.
        self.pulse_reg_c = 0.55

        # ---------------- 5. evidence combination (log-odds) ----------------
        # ECG: score A*(E - 0.5), E in [0,1] = quality-weighted mean over leads of
        # P(fast & regular & wide). A = 6 -> a lead in clean VT gives +3 (odds 20:1), a clean
        # non-VT lead gives -3.
        self.w_ecg = 6.0
        # Contradiction from a clean lead showing a regular slow rhythm (artefact in the other lead):
        self.w_contra = 2.0
        # Chronic rhythm: an alarm marks a *change*. A monitor confirms VT within ~5 beats (< 5 s), so
        # a wide fast rhythm already present, at the same rate, in a window ending >= 7 s before onset
        # (outside the decision span) is a pre-existing wide-QRS rhythm (bundle-branch block or
        # aberrant sinus/supraventricular tachycardia, paced rhythm), not the new event. It is applied
        # as a gate: a lead's VT evidence is multiplied by (1 - P(unchanged)), so an unchanged rhythm
        # counts exactly like a non-VT lead (no free weight).
        self.base_min_end = int(round(7.0 / 0.5))  # baseline window index k >= 14 (ends >= 7 s before)
        # "Same rate": the log ratio of periods is < 0.10 (10 %). Sinus or ectopic atrial tachycardias
        # drift by a few % over 10 s, while VT onset changes the rate abruptly. Width 0.03.
        self.same_rate_c, self.same_rate_w = 0.10, 0.03
        # Pulse veto: a regular pulse at < 100 bpm with preserved amplitude during the window is
        # incompatible with VT (ventricles cannot beat > 100/min while the arteries receive a normal
        # pulse < 100/min). ABP is a direct pressure measurement -> -4 (odds 1:55); PPG is more
        # artefact-prone (motion, vasoconstriction) -> -3.
        self.w_veto_abp, self.w_veto_ppg = 4.0, 3.0
        # Pulse collapse with a previously regular pulse supports VT: ABP +2, PPG +1 (PPG drops also
        # when the finger probe moves, so it is weaker evidence).
        self.w_drop_abp, self.w_drop_ppg = 2.0, 1.0
        # Bias = prior log-odds + decision-cost term.
        #  prior: about 1 in 4 bedside VT alarms is a true VT (published ICU alarm audits:
        #         most VT alarms are false) -> log(0.25/0.75) = -1.1.
        #  cost:  missing a true VT is ~5x worse than keeping a false alarm (same ratio as the
        #         PhysioNet/CinC 2015 scoring rule) -> Bayes threshold shifts by +log(5) = +1.6.
        self.bias = math.log(0.25 / 0.75) + math.log(5.0)  # ~ +0.5

        # ---------------- 6. recovered perfusing rhythm at the alarm onset (iter1) ----------------
        # A monitor announces VT while the run is in progress or within ~1-2 s after it (its own
        # beat-count confirmation latency). If, instead, the whole final 3 s before onset show a
        # perfusing non-VT rhythm (strong arterial upstrokes at < 100/min, no pause) and the ECG shows
        # no VT there, any earlier fast-looking run ended >= 3 s before the alarm: it is not the event
        # being announced (or it was artefact, since a true run that long before onset with an intact
        # pulse after it is the exception). It is a penalty, not a veto: an unequivocal ECG VT
        # (E ~ 1 -> +3.5) still survives it, because missing a true VT is the costliest error.
        # Window of the final segment: 3 s = the analysis window = duration of the shortest qualifying
        # run at 100 bpm (5 x 0.6 s), and longer than the ~2-s announcement latency.
        self.rec_len = int(round(3.0 * fs))                  # 750 samples
        # Upstroke detector on the pulse derivative: a local maximum of dP/dt over +-0.1 s (beats
        # closer than 0.1 s = 600/min do not exist; dicrotic and reflected waves come >= 0.2 s later
        # and are separately judged by the strength test below).
        self.up_half = int(round(0.1 * fs))                  # 25 samples
        # "Strong" (perfusing) upstroke: max dP/dt >= 50 % of the patient's typical beat. dP/dt max
        # tracks contractility x stroke volume; a normally filled beat stays within ~+-30 % of the
        # patient's typical one, while beats during VT (short filling) fall well below half. 50 % is
        # the same fraction used for 'pulse preserved' above.
        self.up_strong = 0.50
        # Recovered rhythm needs:
        #  - >= 3 strong upstrokes in the 3 s (two complete cycles; at 60/min exactly 3). Centre 2.5.
        self.rec_n_c, self.rec_n_w = 2.5, 0.25
        #  - no gap > 1.5 s, edges included (40/min: slower is a pause/bradycardia, not a recovered
        #    rhythm, and an edge gap means the perfusion did not cover the whole segment). Width 0.1 s.
        self.rec_gap_c, self.rec_gap_w = 1.5, 0.1
        #  - no two consecutive intervals < 0.6 s (100/min): a pulse that follows a VT has >= 4 short
        #    intervals in a row; one premature beat (one short interval) is not VT. Width 0.05 s.
        self.rec_fast_c, self.rec_fast_w = 0.6, 0.05
        # ECG side: VT evidence must be absent in the windows ending 0, 0.5 and 1 s before onset
        # (they cover the last 4 s), so a run still visible in the final seconds blocks the term.
        self.rec_k = 3
        # Weights: same reliability ranking as the pulse veto, one unit smaller because this evidence
        # is indirect (it says the run ended, not that it never happened): ABP 3 (odds 1:20), PPG 2.
        self.w_rec_abp, self.w_rec_ppg = 3.0, 2.0

    # ------------------------------------------------------------------
    @staticmethod
    def _sinc_lowpass(fc, ntaps, fs):
        n = torch.arange(ntaps, dtype=torch.float64) - (ntaps - 1) / 2.0
        h = 2.0 * fc / fs * torch.sinc(2.0 * fc / fs * n)                        # ideal low-pass
        h = h * (0.54 - 0.46 * torch.cos(2.0 * math.pi * torch.arange(ntaps) / (ntaps - 1)))  # Hamming
        h = h / h.sum()                                                        # unit DC gain
        return h.float().view(1, 1, -1)

    @staticmethod
    def _conv_same(x, k):
        """x: (M, 1, N); 'same' convolution with edge replication (no artificial step at borders)."""
        L = k.shape[-1]
        left = (L - 1) // 2
        right = L - 1 - left
        xp = F.pad(x, (left, right), mode="replicate")
        return F.conv1d(xp, k)

    def _bandpass(self, x, lp):
        # baseline removal twice, then low-pass
        for _ in range(2):
            x = x - self._conv_same(x, self.ma_kernel)
        return self._conv_same(x, lp)

    def _acf(self, w):
        """Normalised (Pearson-like, unbiased) autocorrelation of windows w (..., W) for lags 0..W/2."""
        W = w.shape[-1]
        w = w - w.mean(-1, keepdim=True)
        nfft = 1 << (2 * W - 1).bit_length()
        X = torch.fft.rfft(w, n=nfft)
        r = torch.fft.irfft(X.real ** 2 + X.imag ** 2, n=nfft)[..., : W // 2 + 1]
        lags = torch.arange(W // 2 + 1, device=w.device, dtype=w.dtype)
        r = r / (W - lags)                                 # unbiased: mean product per overlap
        r = r / (r[..., :1] + 1e-12)                       # r(0) = 1 (gain invariant); 1e-12 guards flat windows
        return r

    def _peak_max(self, r, lo, hi):
        """Maximum autocorrelation over local maxima with lag in [lo, hi); also returns that lag."""
        shp = r.shape
        flat = r.reshape(-1, 1, shp[-1])
        pooled = F.max_pool1d(flat, self.peak_kernel, stride=1, padding=self.peak_kernel // 2)
        is_peak = (flat >= pooled).reshape(shp)
        idx = torch.arange(shp[-1], device=r.device)
        in_rng = (idx >= lo) & (idx < hi)
        cand = torch.where(is_peak & in_rng, r, torch.full_like(r, -1.0))  # -1 = minimum possible correlation
        val, arg = cand.max(-1)
        return val, arg.to(r.dtype)

    def _recovered(self, pul, avail_p):
        """P(the final rec_len samples of each pulse channel are a perfusing rhythm < 100/min).
        pul: (B, 2, N) filtered pulse channels; avail_p: (B, 2). Returns (B, 2)."""
        fs = FS
        B, P, N = pul.shape
        dp = (pul[..., 1:] - pul[..., :-1]) * fs                         # dP/dt (units / s)
        # typical upstroke of the patient: median over the record's 3-s windows of the window maximum
        # (every 3-s window of a beating heart holds >= 1 upstroke at >= 20/min)
        wins = dp.flip(-1).unfold(-1, self.win, self.step)
        ref = wins.amax(-1).median(-1).values.clamp(min=1e-9)            # (B, 2); guard: flat channel
        k = 2 * self.up_half + 1
        mp = F.max_pool1d(dp.reshape(B * P, 1, -1), k, 1, self.up_half).reshape(B, P, -1)
        strong = (dp >= mp) & (dp >= self.up_strong * ref[..., None])
        L = min(self.rec_len, dp.shape[-1])
        out = torch.zeros(B, P, device=pul.device)
        for b in range(B):
            for c in range(P):
                if avail_p[b, c] <= 0:
                    continue
                t = torch.nonzero(strong[b, c, -L:]).flatten().float() / fs   # s from segment start
                n = float(t.numel())
                edges = torch.cat([torch.zeros(1, device=pul.device), t,
                                   torch.full((1,), L / fs, device=pul.device)])
                max_gap = (edges[1:] - edges[:-1]).max()
                iv = t[1:] - t[:-1]
                if iv.numel() >= 2:
                    fast_pair = torch.maximum(iv[1:], iv[:-1]).min()     # fastest pair of intervals
                else:
                    fast_pair = torch.tensor(10.0, device=pul.device)    # no pair: cannot be fast
                out[b, c] = (_sig(torch.tensor(n), self.rec_n_c, self.rec_n_w)
                             * _sig(-max_gap, -self.rec_gap_c, self.rec_gap_w)
                             * _sig(fast_pair, self.rec_fast_c, self.rec_fast_w))
        return out

    # ------------------------------------------------------------------
    def forward(self, x):
        # NaN/inf (dropped samples in some recorders) -> 0, the interface's 'no signal' value
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        B, C, N = x.shape
        fs = FS

        # Interface rule: a channel that is exactly zero everywhere is not connected.
        avail = (x.abs().amax(-1) > 0).float()                         # (B, 4)

        ecg = self._bandpass(x[:, 0:2].reshape(B * 2, 1, N), self.lp_ecg).reshape(B, 2, N)
        pul = self._bandpass(x[:, 2:4].reshape(B * 2, 1, N), self.lp_pulse).reshape(B, 2, N)
        filt = torch.cat([ecg, pul], 1)                                 # (B, 4, N)

        # windows aligned to the alarm onset: flip, unfold, flip back -> window k ends k*step before onset
        W, S = self.win, self.step
        fw = filt.flip(-1).unfold(-1, W, S).flip(-1)                   # (B, 4, K, W), k=0 is last
        rw = x.flip(-1).unfold(-1, W, S).flip(-1)                      # raw windows (saturation)
        K = fw.shape[2]
        Kd = min(K, self.n_decision)

        # ---- amplitude relative to the patient's own record (gain free) ----
        # 5th-95th percentile range: ignores the top/bottom 5 % (37 samples = 150 ms per 3 s), i.e. one
        # isolated spike or electrode pop cannot set the amplitude, while every QRS/pulse peak (> 1 per
        # window and > 5 % of samples near the peak for wide waves) still does.
        q = torch.quantile(fw, torch.tensor([0.05, 0.95], device=x.device), dim=-1)  # (2,B,4,K)
        amp = q[1] - q[0]                                              # robust peak-to-peak
        ref = amp.median(-1, keepdim=True).values                      # typical amplitude over record
        ratio = amp / (ref + 1e-9)            # 1e-9: numerical guard only (far below any ADC LSB)

        fwd, rwd, ratio_d = fw[:, :, :Kd], rw[:, :, :Kd], ratio[:, :, :Kd]

        # ---- rhythm: autocorrelation ----
        r = self._acf(fwd)                                             # (B, 4, Kd, W/2+1)
        r_fast, lag_fast = self._peak_max(r, *self.lag_fast)
        r_slow, _ = self._peak_max(r, *self.lag_slow)
        fast_reg = _sig(r_fast, self.acf_c, self.acf_w)                # regular rhythm 100-300 bpm
        slow_only = _sig(r_slow, self.acf_c, self.acf_w) * _sig(-r_fast, -self.nofast_c, self.nofast_w)

        # ---- ECG morphology: Rice mean frequency -> width ----
        e = fwd[:, 0:2]
        e = e - e.mean(-1, keepdim=True)
        d = e[..., 1:] - e[..., :-1]
        # Rice mean frequency sqrt(E[x'^2]/E[x^2])/(2 pi), x' by first difference (exact to 2 % below
        # 35 Hz since 2 sin(pi f/fs) ~ 2 pi f/fs); 1e-12 guards flat windows.
        fm = torch.sqrt((d ** 2).mean(-1) / ((e ** 2).mean(-1) + 1e-12)) * fs / (2 * math.pi)  # Hz
        wide = _sig(-fm, -self.fm_wide, self.fm_w)                     # 1 when f_m below threshold

        # ---- ECG quality ----
        rng = (rwd[:, 0:2].amax(-1) - rwd[:, 0:2].amin(-1)).unsqueeze(-1) + 1e-9  # numerical guard
        at_rail = ((rwd[:, 0:2].amax(-1, keepdim=True) - rwd[:, 0:2]) < self.sat_tol * rng) | \
                  ((rwd[:, 0:2] - rwd[:, 0:2].amin(-1, keepdim=True)) < self.sat_tol * rng)
        sat_frac = at_rail.float().mean(-1)
        qual = (avail[:, 0:2, None]
                * _sig(ratio_d[:, 0:2], self.flat_c, self.flat_w)        # not lead-off / flat
                * _sig(-ratio_d[:, 0:2], -self.jump_c, self.jump_w)      # no absurd jump
                * _sig(-sat_frac, -self.sat_c, self.sat_w)               # not clipped
                * _sig(-fm, -self.fm_noise_c, self.fm_noise_w))          # not EMG noise
        # ---- chronic (pre-existing) wide fast rhythm: compare with the earliest window ----
        if K - 1 >= self.base_min_end:
            eb = fw[:, 0:2, K - 1:K]                                    # (B, 2, 1, W)
            rb = self._acf(eb)
            rbf, lagb = self._peak_max(rb, *self.lag_fast)
            ebc = eb - eb.mean(-1, keepdim=True)
            db = ebc[..., 1:] - ebc[..., :-1]
            fmb = torch.sqrt((db ** 2).mean(-1) / ((ebc ** 2).mean(-1) + 1e-12)) * fs / (2 * math.pi)
            base_vt = (_sig(rbf, self.acf_c, self.acf_w) * _sig(-fmb, -self.fm_wide, self.fm_w)
                       * _sig(-fmb, -self.fm_noise_c, self.fm_noise_w))          # (B, 2, 1)
            same_rate = _sig(-torch.abs(torch.log(lag_fast[:, 0:2].clamp(min=1.0) / lagb.clamp(min=1.0))),
                             -self.same_rate_c, self.same_rate_w)               # (B, 2, Kd)
            unchanged = base_vt * same_rate                             # (B, 2, Kd)
        else:
            unchanged = torch.zeros_like(fast_reg[:, 0:2])              # record too short: no baseline

        vt_lead = fast_reg[:, 0:2] * wide * (1 - unchanged)             # (B, 2, Kd)
        # Quality-weighted mean over the ECG leads. The 1e-3 pseudo-weight (0.1 % of one clean lead)
        # makes E -> 0 when no lead is readable: an alarm that no readable ECG supports is treated as
        # artefact (pure noise is the commonest cause of false VT alarms) unless pulse collapse says VT.
        E = (qual * vt_lead).sum(1) / (qual.sum(1) + 1e-3)              # (B, Kd)
        contra = (qual * slow_only[:, 0:2] * (1 - wide)).sum(1) / (qual.sum(1) + 1e-3)  # same pseudo-weight

        # ---- pulse channels (2 = PPG, 3 = ABP) ----
        # reference pulsatility: was the channel a regular pulse during the record? (median over windows)
        r_all = self._acf(fw[:, 2:4])
        rf_all, _ = self._peak_max(r_all, *self.lag_fast)
        rs_all, _ = self._peak_max(r_all, *self.lag_slow)
        # median over the record's windows: the channel was a regular pulse most of the time
        ref_ok = _sig(torch.maximum(rf_all, rs_all), self.pulse_reg_c, self.acf_w).median(-1).values  # (B,2)
        pa = avail[:, 2:4, None]
        veto = (pa * _sig(r_slow[:, 2:4], self.pulse_reg_c, self.acf_w)
                * _sig(-r_fast[:, 2:4], -self.nofast_c, self.nofast_w)
                * _sig(ratio_d[:, 2:4], self.pulse_keep_c, self.pulse_keep_w))       # (B, 2, Kd)
        drop = pa * ref_ok[:, :, None] * _sig(-ratio_d[:, 2:4], -self.pulse_drop_c, self.pulse_drop_w)

        veto_term = torch.maximum(self.w_veto_ppg * veto[:, 0], self.w_veto_abp * veto[:, 1])
        drop_term = torch.maximum(self.w_drop_ppg * drop[:, 0], self.w_drop_abp * drop[:, 1])

        # ---- recovered perfusing rhythm in the final 3 s (iter1) ----
        rec_p = self._recovered(pul, avail[:, 2:4])                       # (B, 2)
        no_vt_end = 1.0 - E[:, : self.rec_k].max(-1).values               # (B,)
        rec_term = no_vt_end * torch.maximum(self.w_rec_ppg * rec_p[:, 0], self.w_rec_abp * rec_p[:, 1])

        # E = 0.5 is the neutral point of the soft conjunction (one lead for, one against).
        score_w = (self.bias + self.w_ecg * (E - 0.5) - self.w_contra * contra
                   - veto_term + drop_term)                            # (B, Kd)
        score_w = score_w - rec_term[:, None]   # global: the run, wherever it was, is not the alarm event
        # a VT run anywhere in the decision span triggers the alarm -> maximum over windows (OR)
        score = score_w.max(-1).values
        # symmetric logits: their difference is the log-odds score, softmax gives P(true VT) = sigmoid(score)
        return torch.stack([-0.5 * score, 0.5 * score], dim=1)
