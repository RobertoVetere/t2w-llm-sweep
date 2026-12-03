"""iter1: bearing-fault network for a railway axlebox, written from bearing physics (no fitting).

Input  x: (B, 1, 192000)  4 s at 48 kHz, axle speed `rpm` given at construction.
Output logits (B, 4): Normal, IR, B, OR.

Pipeline (all weights from formulas):
  Conv1d band-pass bank (5 resonance bands) -> |.| (rectification) -> AvgPool (envelope at 3 kHz)
  -> Hann window + rFFT over the WHOLE 4 s window (0.25 Hz resolution)
  -> for each expected fault line: peak power within a speed/slip tolerance, divided by the local noise floor
     (median of nearby bins that are NOT on any expected line) -> scale-free line SNR
  -> per-line evidence = log10(SNR / 1%-false-alarm level of pure noise), clipped at 0
  -> per-class weighted mean of line evidence, max over bands -> logits [TAU, IR, B, OR].

Main differences with v1 (see REASONING_iter1.md):
  * v1 normalised the envelope spectrum with LayerNorm whose eps (1e-5) is far larger than the variance of the
    spectrum of a real accelerometer signal (amplitudes ~1e-2), so all z-scores collapsed to ~0: the decision was
    amplitude dependent and the network was blind. Here the normalisation is a ratio to a local noise floor, so it is
    invariant to sensor gain.
  * v1 worked on 0.5 s chunks (2 Hz resolution). At a few hundred rpm the fault lines are a few Hz apart from their
    sidebands; the full 4 s window is used (0.25 Hz resolution).
  * Lines of different classes that coincide for this geometry (e.g. 4*BSF ~= BPFI + 2*fr here) or that coincide with
    shaft harmonics are declared ambiguous and not used, so one class cannot steal another's evidence.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders

FS = 48000                      # sampling rate of the axlebox accelerometer (Hz)
TAPS = 255                      # FIR length: transition width ~ 3.3*FS/TAPS ~ 620 Hz, narrower than any band
POOL = 16                       # envelope rate FS/16 = 3000 Hz -> Nyquist 1500 Hz > 3*BPFI + 2 fr at 2000 rpm
FENV = FS / POOL                # (BPFI <= ~11 orders for 9..20 rolling elements: 3*11*33.3 Hz = 1100 Hz < 1500 Hz)
FMAX_LINE = 0.8 * FENV / 2      # lines above 80 % of envelope Nyquist are not used (pool roll-off / aliasing)
FMIN_LINE = 2.0                 # below 2 Hz the envelope spectrum is dominated by load/speed drift, not impacts
# Resonance bands excited by the impacts (same physical choice as v1: structural resonances of the housing, 1-22 kHz)
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]

# Frequency tolerance of a line: rolling elements slip (BSF/FTF can be 1-2 % below theory, BPFI/BPFO ~1 %) and the
# rpm reading of the train has ~0.5 % error -> 1.5 % of the line frequency, plus 2 FFT bins for the Hann main lobe.
REL_TOL = 0.015
BIN_TOL = 2
# Noise floor window: +-3 shaft orders around the line (wide enough to contain many noise bins after excluding all
# expected lines, narrow enough to follow the slope of the envelope spectrum), and never narrower than +-5 Hz.
BG_ORDERS = 3.0
BG_MIN_HZ = 5.0
MIN_BG = 30                     # median of >= 30 Exp(1) bins: relative error of the floor ~ 1/sqrt(30) ~ 20 %
# False-alarm level: for pure noise the power of an FFT bin divided by its mean is Exp(1). The max of n bins exceeds x
# with probability ~ n*exp(-x); a 1 % false alarm per line gives x = ln(100 n).
PFA = 0.01
# Decision threshold on the weighted mean of log10 evidence: 0.3 = the class lines are on average a factor 2 (3 dB)
# above their 1 %-false-alarm level (or a third of them 8x above). Pure noise gives ~0 (each line clipped at 0 with
# prob. 99 %); a developed fault gives lines tens to hundreds of times the noise floor (evidence 1-2).
TAU = 0.3
# Shaft harmonics are present in any running machine (unbalance, wheel out-of-round, load modulation; and an IR fault
# itself modulates the envelope at fr). Bins on k*fr, k = 1..K_SHAFT, are removed from the peak search of fault lines.
# Shaft harmonics have no slip, only the rpm reading error (0.5 %), so their exclusion width is 0.5 % + 2 bins.
K_SHAFT = 60
SHAFT_REL_TOL = 0.005


def bandpass(lo, hi, n=TAPS):
    """Windowed-sinc band-pass, unit energy (same formula as v1)."""
    t = np.arange(n) - (n - 1) / 2
    lp = lambda fc: 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())


def class_lines(fr):
    """Expected envelope-spectrum lines per class, from bearing kinematics: list of (Hz, weight, carrier index).
    carrier index = position (in the same list) of the line whose amplitude modulation creates this sideband, or -1.
    IR : defect on the rotating inner ring -> impacts at BPFI, amplitude-modulated once per revolution by the load
         zone -> harmonics k*BPFI with sidebands +-fr (strong) and +-2fr (weaker: Fourier series of the load-zone
         window decays). Sidebands +-3fr are listed with weight 0: they are not scored but they make a line of
         another class that falls on them ambiguous.
    B  : a roller defect hits both races -> 2*BSF dominant, BSF weaker (asymmetry of the two contacts); the roller
         travels with the cage through the load zone -> sidebands +-FTF around 2*BSF (+-2 FTF only for ambiguity).
    OR : defect fixed in the load zone -> pure harmonics of BPFO, no modulation.
    """
    o = fault_orders()
    bpfi, bpfo, bsf, ftf = o["bpfi"] * fr, o["bpfo"] * fr, o["bsf"] * fr, o["ftf"] * fr
    ir = []
    for k, wk in [(1, 1.0), (2, 1.0), (3, 0.5)]:          # harmonic weights: impulse train, slow decay
        c = len(ir)
        ir.append((k * bpfi, wk, -1))
        for m, wm in [(1, 0.5), (2, 0.25), (3, 0.0)]:    # load-zone modulation sidebands, relative weights
            ir.append((k * bpfi - m * fr, wk * wm, c))
            ir.append((k * bpfi + m * fr, wk * wm, c))
    b = [(2 * bsf, 1.0, -1), (4 * bsf, 1.0, -1), (bsf, 0.5, -1), (3 * bsf, 0.25, -1),
         (2 * bsf - ftf, 0.5, 0), (2 * bsf + ftf, 0.5, 0), (2 * bsf - 2 * ftf, 0.0, 0), (2 * bsf + 2 * ftf, 0.0, 0)]
    orr = [(bpfo, 1.0, -1), (2 * bpfo, 1.0, -1), (3 * bpfo, 0.5, -1)]
    return {"IR": ir, "B": b, "OR": orr}


class Net(nn.Module):
    def __init__(self, rpm, n_samples=192000):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) band-pass bank (one channel per resonance band)
        self.fb = nn.Conv1d(1, K, TAPS, bias=False)
        w = np.zeros((K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            w[k, 0] = bandpass(lo, hi)[::-1]             # torch conv1d is a correlation
        # 2) envelope: |y| then moving average + decimation (low-pass)
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (n_samples - TAPS + 1) // POOL
        self.L = L
        hann = np.hanning(L)
        self.register_buffer("hann", torch.tensor(hann / hann.sum(), dtype=torch.float32))
        df = FENV / L                                    # envelope-spectrum resolution (Hz)
        nb = L // 2 + 1
        freqs = np.arange(nb) * df

        def tol(f):
            return REL_TOL * f + BIN_TOL * df

        lines = class_lines(fr)
        # 3) ambiguity: a line within tolerance of a line of another class carries no class-specific information
        #    -> weight 0. Bins on shaft harmonics are removed from the peak search; if nothing is left, line dropped.
        shaft = [k * fr for k in range(1, K_SHAFT + 1)]
        on_shaft = np.zeros(nb, bool)
        for f in shaft:
            on_shaft |= np.abs(freqs - f) <= SHAFT_REL_TOL * f + BIN_TOL * df
        all_lines = [(c, f) for c in lines for f, _, _ in lines[c]]
        win = lambda f: np.where((np.abs(freqs - f) <= tol(f)) & ~on_shaft)[0]   # peak-search bins of a line
        # All lines are evaluated (carriers are needed to gate their sidebands even when they are not scored);
        # a line gets weight 0 when it is out of range, when more than half of its search window lies on shaft
        # harmonics (cannot be told apart from them), or when it coincides with a line of another class.
        flat = []                                        # (class, Hz, weight, global index of carrier or -1)
        for c in ["IR", "B", "OR"]:
            base = len(flat)
            for f, wt, car in lines[c]:
                n_all = int(np.sum(np.abs(freqs - f) <= tol(f)))
                ok = FMIN_LINE <= f <= FMAX_LINE and 2 * len(win(f)) >= n_all
                ok = ok and not any(c2 != c and abs(f - f2) <= max(tol(f), tol(f2)) for c2, f2 in all_lines)
                if not (FMIN_LINE <= f <= FMAX_LINE) or len(win(f)) == 0:
                    f, wt, ok = min(max(f, FMIN_LINE), FMAX_LINE), 0.0, False   # placeholder, never scored
                flat.append((c, f, wt if ok else 0.0, base + car if car >= 0 else -1))
        self.sel = {c: [(f, w) for c2, f, w, _ in flat if c2 == c and w > 0] for c in ["IR", "B", "OR"]}
        # every expected line (all classes + shaft harmonics) is excluded from the noise-floor estimate. The exclusion
        # is the Hann main lobe (2 bins) + rpm error (0.5 %): a line displaced further by slip only touches a few of
        # the many floor bins, and the median ignores it.
        excl = on_shaft.copy()
        for f in [f for _, f in all_lines]:
            excl |= np.abs(freqs - f) <= SHAFT_REL_TOL * f + BIN_TOL * df
        excl[freqs < FMIN_LINE] = True

        self.nl = len(flat)
        npk = max(1, max(len(win(f)) for _, f, _, _ in flat))
        pk_idx = np.zeros((self.nl, npk), np.int64)
        thr = np.zeros(self.nl)
        bg_lists = []
        for i, (c, f, wt, car) in enumerate(flat):
            idx = win(f)
            if len(idx) == 0:                            # placeholder line (weight 0): any bin will do
                idx = np.array([int(round(f / df))])
            pk_idx[i] = idx[np.minimum(np.arange(npk), len(idx) - 1)]   # pad by repetition (max unaffected)
            # 1 % false-alarm level of the max of len(idx) Exp(1) bins, in units of the mean noise power
            thr[i] = math.log(len(idx) / PFA)
            half = max(BG_ORDERS * fr, BG_MIN_HZ)
            bg = np.where((np.abs(freqs - f) <= half) & ~excl)[0]
            while len(bg) < MIN_BG:                      # widen until the median rests on enough noise bins
                half *= 1.5
                bg = np.where((np.abs(freqs - f) <= half) & ~excl)[0]
            bg_lists.append(bg)
        nbg = max(len(b) for b in bg_lists)
        bg_idx = np.zeros((self.nl, nbg), np.int64)
        bg_valid = np.zeros((self.nl, nbg), bool)
        for i, bg in enumerate(bg_lists):
            bg_idx[i, :len(bg)] = bg
            bg_valid[i, :len(bg)] = True
        # class weights: weighted mean over the lines kept for each class
        Wc = np.zeros((3, self.nl))
        for i, (c, f, wt, car) in enumerate(flat):
            Wc[["IR", "B", "OR"].index(c), i] = wt
        s = Wc.sum(1, keepdims=True)
        Wc = np.where(s > 0, Wc / np.maximum(s, 1e-12), 0.0)
        # carrier gating: a sideband of an amplitude-modulated impulse train cannot exceed its carrier (the load-zone
        # window is non-negative, so its Fourier coefficients satisfy |c_m| <= c_0) -> ev_sideband <= ev_carrier.
        self.register_buffer("carrier", torch.tensor([car if car >= 0 else i for i, (_, _, _, car) in enumerate(flat)]))
        self.register_buffer("pk_idx", torch.tensor(pk_idx))
        self.register_buffer("bg_idx", torch.tensor(bg_idx))
        self.register_buffer("bg_valid", torch.tensor(bg_valid))
        # Exp(1) noise: median = ln 2 * mean -> mean noise power = median / ln 2
        self.register_buffer("log_thr", torch.tensor(np.log10(thr), dtype=torch.float32))
        self.register_buffer("Wc", torch.tensor(Wc, dtype=torch.float32))
        self.register_buffer("tau", torch.tensor(TAU, dtype=torch.float32))
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        B = x.shape[0]
        e = self.pool(torch.abs(self.fb(x)))                     # (B, K, L) envelopes
        e = e - e.mean(-1, keepdim=True)
        P = torch.fft.rfft(e * self.hann, dim=-1).abs() ** 2     # (B, K, nb) envelope power spectrum
        pk = P[..., self.pk_idx].amax(-1)                        # (B, K, nl) line peak power
        bg = P[..., self.bg_idx].masked_fill(~self.bg_valid, float("nan"))
        floor = torch.nanmedian(bg, dim=-1).values / math.log(2.0)   # mean noise power near each line
        snr = pk / floor.clamp_min(torch.finfo(P.dtype).tiny)
        ev = torch.relu(torch.log10(snr.clamp_min(1e-30)) - self.log_thr)  # evidence above 1 % false alarm
        ev = torch.minimum(ev, ev[..., self.carrier])            # sidebands gated by their carrier
        sc = ev @ self.Wc.T                                      # (B, K, 3) weighted mean per class
        return sc.amax(1)                                        # best resonance band

    def forward(self, x):
        sc = self.scores(x)
        normal = self.tau.expand(x.shape[0], 1)
        return torch.cat([normal, sc], dim=1)
