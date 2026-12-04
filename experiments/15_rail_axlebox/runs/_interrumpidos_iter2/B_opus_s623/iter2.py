"""Bearing network, iteration 1 (railway axlebox).  Written by reasoning from bearing physics; no fitted weights.

Changes with respect to v1 (`t2w_base.HandNet` applied to eight 0.5 s chunks):
  * The whole 4 s window feeds one envelope spectrum (Welch average of Hann segments whose length is set by the
    cage frequency: 4 bins per FTF spacing; 0.86 Hz bins at 500 rpm instead of v1's 2 Hz).  The cage frequency
    (FTF ~0.4x shaft = 1.4-4 Hz on this line) was below v1's 5 Hz grid and below its resolution.  The envelope
    rate is 3000 Hz, so 3*BPFI is inside the spectrum up to 2000 rpm (v1's 600 Hz grid even crashed there).
  * Demodulation bands from 2 kHz up (below that, wheel/rail/suspension modulation dominates the envelope).
  * Envelope spectra are flattened by the known noise shape and divided by their MEDIAN (robust background), not
    z-scored by mean/std, which the strong deterministic lines of a railway vehicle inflate.
  * Rolling-element (B) class: a roller defect = an impact train at 2*BSF (the defect hits both races once per
    spin) whose amplitude is MODULATED AT THE CAGE FREQUENCY FTF, because the cage carries the defect in and out
    of the load zone.  B score = soft AND (minimum) of
        carrier evidence    = strongest line of the BSF family {2BSF, 4BSF, BSF, 2BSF+-FTF, 4BSF+-FTF}
        modulation evidence = FTF and 2FTF weighted by the Fourier amplitudes of the Stribeck load zone (1, 0.45)
    v1 averaged 2BSF/4BSF/BSF only, ignored the modulation, and the fault was averaged away.
  * IR and OR keep the v1 templates (same harmonics, same relative weights) on the new spectrum.
  * All lines of a family are read at a COMMON slip hypothesis (grid over +-1 % race / +-2 % rolling element).
  * Each class has its own noise threshold from the Welch/Gamma statistics and the number of looks it makes
    (false-alarm budget ALPHA); logits are TAU * score / threshold, Normal = TAU.
  * Lines of one class that coincide with lines of another class (or with 1x shaft for the modulation terms)
    are dropped from that class, so that a geometry change cannot make one fault look like another.
All fault frequencies come from t2w_base.fault_orders(), so geometry and speed can be changed.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders

FS = 48000
WIN = 192000                     # 4 s window
TAPS = 255                       # same FIR length as v1 (transition width ~ 4*FS/TAPS ~ 750 Hz, fine for kHz bands)
POOL = 16                        # envelope rate 3000 Hz -> Nyquist 1500 Hz > 3*BPFI at 2000 rpm (~880 Hz)
FENV = FS / POOL
N_RES = 4                        # envelope-spectrum bins per cage-frequency spacing (see Net.__init__)
# Demodulation bands: structural resonances excited by rolling-contact impacts lie in the kHz range.  Below
# ~2 kHz an axlebox accelerometer is dominated by wheel/rail, gear and suspension vibration whose envelope carries
# slow running modulations unrelated to the bearing, so the bank starts at 2 kHz (octave-wide bands up to
# Nyquist-limited 22 kHz; octaves keep relative bandwidth constant, as resonances are spread proportionally).
BANDS = [(2000, 4000), (4000, 8000), (8000, 12000), (12000, 16000), (16000, 22000)]
# Background range for the median: from 0.2x shaft (below the cage frequency ~0.4x) to 30x shaft (above
# 3*BPFI, the highest template line, ~26.4x for this bearing); capped below the envelope Nyquist.
ORD_LO, ORD_HI = 0.2, 30.0
# Speed-tolerance of a line.  Race-defect lines (IR/OR) follow the races: slip ~1 %.  Rolling-element and cage
# lines depend on roller spin and cage speed, which slip more (1-2 % reported in the literature): use 2 %.
SLIP_RACE, SLIP_ROLL = 0.01, 0.02
SLIP_STEP = 0.0025               # upper bound of the slip-hypothesis grid step (see Net.__init__)
# Logit scale.  Normal logit = TAU (as v1); a fault logit = TAU * score / threshold, so Normal wins exactly when
# no class score exceeds its own noise threshold, and fault classes are compared in units of their thresholds.
TAU = 3.0
# False-alarm budget per class and per window.  Each class threshold is the amplitude ratio that pure noise
# exceeds with probability ALPHA after all the looks the class makes (Bonferroni over bins x slips x bands).
# ALPHA = 0.1 % per class (~0.3 % of healthy windows flagged before any persistence logic over consecutive
# windows).  For a single 4 s periodogram this gives a per-line threshold ~4 (v1 used 3 with fewer looks and
# with 8-chunk averaging); with Welch averaging the same budget gives lower thresholds (noise scatters less).
ALPHA = 0.001
# Correlation of Hann segments with 50 % overlap (Welch 1967), used for the effective number of averages.
C_HANN50 = 0.167


def gamma_quantile(k, p):
    """x with P(Gamma(k, 1/k) > x) = p (mean-1 Gamma = Welch power average of k independent exponentials);
    solved by bisection on the regularised incomplete gamma function (a closed-form distribution, no data)."""
    kk = torch.tensor(float(k), dtype=torch.float64)
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if torch.special.gammaincc(kk, torch.tensor(mid * k, dtype=torch.float64)).item() > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ratio_threshold(n_eff, p):
    """Amplitude/median ratio exceeded by a noise bin with probability p in a Welch spectrum of n_eff averages.
    n_eff = 1 gives the Rayleigh result sqrt(-ln p / ln 2)."""
    return math.sqrt(gamma_quantile(n_eff, p) / gamma_quantile(n_eff, 0.5))


CLASSES = ["Normal", "IR", "B", "OR"]


def bandpass(lo, hi, n=TAPS):
    """Windowed-sinc band-pass, unit energy (same design as v1)."""
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())


def load_zone_harmonics(eps=0.5, n=10.0 / 9.0, nharm=2):
    """Relative Fourier amplitudes of the load-zone window seen by a defect that turns with the cage.
    Stribeck/Palmgren load distribution q(psi) = qmax * (1 - (1 - cos psi) / (2 eps))^n inside the load zone,
    eps = 0.5 (radial load, nominal zero clearance -> load zone +-90 deg), n = 10/9 for line (roller) contact
    (n = 3/2 for balls changes the 2nd harmonic only from 0.45 to 0.52).  Result ~ [1, 0.45]."""
    psi = np.linspace(-np.pi, np.pi, 20001)
    q = np.clip(1 - (1 - np.cos(psi)) / (2 * eps), 0, None) ** n
    a = np.array([abs((q * np.cos(k * psi)).sum()) for k in range(1, nharm + 1)])   # Fourier integrals (uniform grid)
    return a / a[0]


def line_sets():
    """Lines (in shaft orders) and their relative weights, from fault_orders() only."""
    o = fault_orders()
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    lz = load_zone_harmonics()
    return {
        # v1 templates, unchanged (weights 1, 1, 0.5, 0.5: fundamental and 3rd harmonic, 1x sidebands at half
        # weight because the IR defect rotates with the shaft and is amplitude-modulated at 1x).
        "IR": [(bpfi, 1.0, SLIP_RACE), (3 * bpfi, 1.0, SLIP_RACE),
               (bpfi - 1, 0.5, SLIP_RACE), (bpfi + 1, 0.5, SLIP_RACE)],
        # v1 template: OR is stationary in the load zone -> unmodulated BPFO and 2*BPFO.
        "OR": [(bpfo, 1.0, SLIP_RACE), (2 * bpfo, 1.0, SLIP_RACE)],
        # B carrier: a roller defect strikes outer and inner race once per spin -> 2*BSF and its harmonic 4*BSF;
        # BSF itself appears when the two strikes differ.  Cage modulation creates sidebands at +-FTF.
        "Bcar": [(2 * bsf, 1.0, SLIP_ROLL), (4 * bsf, 1.0, SLIP_ROLL), (bsf, 1.0, SLIP_ROLL),
                 (2 * bsf - ftf, 1.0, SLIP_ROLL), (2 * bsf + ftf, 1.0, SLIP_ROLL),
                 (4 * bsf - ftf, 1.0, SLIP_ROLL), (4 * bsf + ftf, 1.0, SLIP_ROLL)],
        # B modulation: the defect passes through the load zone once per cage revolution -> FTF and 2*FTF, with
        # weights = Fourier amplitudes of the load-zone window (matched filter), see load_zone_harmonics().
        "Bmod": [(ftf, lz[0], SLIP_ROLL), (2 * ftf, lz[1], SLIP_ROLL)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) filter bank as in v1: channel 2k = +h_k, 2k+1 = -h_k; ReLU then pair sum = |y| (full-wave rectifier)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 2) low-pass + decimation of the rectified signal = envelope at 3000 Hz (sinc response: -1.3 dB at 900 Hz)
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # Envelope spectrum = Welch average of Hann-windowed segments (50 % overlap).  Segment length from the
        # resolution the physics needs: the closest lines to separate are a carrier and its cage sideband,
        # FTF*fr apart; the Hann main lobe is +-2 bins, so N_RES = 4 bins per FTF spacing separates them.
        # Longer segments would only add variance (a single 4 s periodogram has full Rayleigh scatter in every
        # bin, which produced noise "lines" above threshold at high speed); at low speed (FTF*fr ~ 1.4 Hz at
        # 200 rpm) the whole 4 s window is used, at 500 rpm ~1.2 s segments (5 averages), at 2000 rpm ~0.3 s (25).
        ftf_hz = fault_orders()["ftf"] * fr
        Lseg = int(min(L, round(N_RES / ftf_hz * FENV)))
        self.Lseg, self.hop = Lseg, max(Lseg // 2, 1)
        # Hann window (sidelobes -31 dB, so strong 1x/gear lines do not leak onto neighbouring fault lines)
        self.register_buffer("hann", torch.tensor(np.hanning(Lseg), dtype=torch.float32))
        freqs = np.fft.rfftfreq(Lseg, 1.0 / FENV)
        df = freqs[1]
        fmax = 0.95 * FENV / 2
        # Expected envelope-spectrum shape of broadband noise in band k (known, not measured): the envelope of a
        # band of width W has a continuum whose power falls linearly, ~ (1 - f/W) (self-convolution of a flat
        # band), and the average-pool low-pass multiplies the amplitude by |sinc(f/FENV)|.  Dividing by this shape
        # flattens the background, so the median is a fair reference for lines at low AND high orders.
        shape = np.zeros((K, len(freqs)))
        for k, (lo, hi) in enumerate(BANDS):
            shape[k] = np.sqrt(np.clip(1 - freqs / (hi - lo), 1e-3, None)) * np.abs(np.sinc(freqs / FENV))
        self.register_buffer("shape", torch.tensor(shape, dtype=torch.float32))
        # 3) background bins for the median: from 0.2x shaft (below the cage frequency ~0.4x) to 30x shaft (above
        #    3*BPFI ~26.4x, the highest template line).  A single robust level per band: fault families of a roller
        #    defect come with dense sideband clusters (+-FTF), which would raise a local (running) median and hide
        #    the family; the global median over ~100x more bins is unaffected by them.
        bg = np.where((freqs >= ORD_LO * fr) & (freqs <= min(ORD_HI * fr, fmax)))[0]
        self.register_buffer("bg_idx", torch.tensor(bg, dtype=torch.long))
        # 4) line gathering with a COMMON SLIP HYPOTHESIS.  Real fault frequencies deviate from the kinematic
        #    values by a slip factor (1+s) that is the same for all lines of a family (they are linked by the
        #    kinematics: FTF, BSF, BPFO, BPFI all scale with the cage/roller speed ratio).  Instead of letting every
        #    line pick the largest bin in a wide window independently (the max
        #    of many noise bins per line, which produced false alarms), the network tests a grid of slip values and,
        #    for each, reads every line at f0*(1+s) +- 1 bin (the Hann main lobe is +-2 bins wide, a line between
        #    two bins is captured by the nearer one).  Grid step = 2 df / f_max (f_max = highest line in Hz), so that
        #    between neighbouring hypotheses every line moves by at most two bins: the 3-bin read-outs of
        #    neighbouring hypotheses tile the frequency axis without gaps, so the true line is always read, while
        #    the number of (nearly independent) noise looks is kept as small as possible.  Capped at
        #    0.25 % (low speeds) to keep the low lines centred.
        sets = line_sets()
        f_max = max(m for l in sets.values() for m, _, _ in l) * fr
        step = min(SLIP_STEP, 2 * df / f_max)
        nstep = int(math.ceil(SLIP_ROLL / step))
        self.slips = np.arange(-nstep, nstep + 1) * step
        self.register_buffer("race_ok", torch.tensor(np.abs(self.slips) <= SLIP_RACE + 1e-9))

        def tol(f0, slip):
            return slip * f0 + df

        def far_from(m, s, others):
            # drop a line if it lies within the combined tolerance of a line of another family (ambiguous)
            return all(abs(m - g) * fr > tol(m * fr, s) + tol(g * fr, s2) for g, s2 in others)

        fam = {}
        for name, lines in sets.items():
            others = [(m, s) for n2, l2 in sets.items() if n2 != name
                      and not (name.startswith("B") and n2.startswith("B")) for m, _, s in l2]
            if name == "Bmod":       # 1x shaft (wheel out-of-round, unbalance) is ubiquitous in rail vehicles
                others = others + [(1.0, SLIP_RACE)]
            fam[name] = [(m, wt, s) for m, wt, s in lines
                         if m > 0 and m * fr * (1 + SLIP_ROLL) + df < fmax and far_from(m, s, others)]
        self.fam_names = ["IR", "OR", "Bcar", "Bmod"]
        per_line = [(fi, wt, m) for fi, name in enumerate(self.fam_names) for m, wt, s in fam[name]]
        # noise thresholds per class (see ALPHA): looks = distinct bins scanned by every line (3-bin read-out
        # plus the slip range) x bands; the B looks include carrier and modulation lines (conservative).
        nseg = (L - Lseg) // self.hop + 1
        n_eff = nseg / (1 + 2 * C_HANN50 ** 2 * (nseg - 1) / nseg)
        looks = np.zeros(3)                                  # IR, B, OR
        cls_of = {0: 0, 1: 2, 2: 1, 3: 1}
        for fi, name in enumerate(self.fam_names):
            for m, _, s in fam[name]:
                looks[cls_of[fi]] += (3 + 2 * s * m * fr / df) * K
        self.thr = np.array([ratio_threshold(n_eff, ALPHA / max(nl_, 1)) for nl_ in looks])
        self.n_eff = n_eff
        nl = len(per_line)
        idx = np.zeros((len(self.slips), nl, 3), dtype=np.int64)
        for h, sl in enumerate(self.slips):
            for li, (_, _, m) in enumerate(per_line):
                c = int(round(m * fr * (1 + sl) / df))
                idx[h, li] = np.clip([c - 1, c, c + 1], 1, len(freqs) - 1)   # never the DC bin
        self.nl, self.F = nl, len(freqs)
        self.register_buffer("idx", torch.tensor(idx.reshape(-1), dtype=torch.long))
        # weighted mean inside the IR and OR families (v1 template weights normalised to sum 1)
        Wm = np.zeros((2, nl))
        for li, (fi, wt, _) in enumerate(per_line):
            if fi < 2:
                Wm[fi, li] = wt
        Wm /= np.maximum(Wm.sum(1, keepdims=True), 1e-12)
        self.register_buffer("Wm", torch.tensor(Wm, dtype=torch.float32))
        # B carrier: max over the BSF-family lines (which harmonic dominates depends on the transmission path and
        # on the defect size, so no line is privileged; ratios are >= 0, so masked lines = 0 never win)
        Mb = np.zeros((1, nl))
        for li, (fi, _, _) in enumerate(per_line):
            if fi == 2:
                Mb[0, li] = 1.0
        self.register_buffer("Mb", torch.tensor(Mb, dtype=torch.float32))
        # B modulation: weighted mean of FTF and 2FTF with the load-zone Fourier amplitudes (matched filter).  The
        # fundamental dominates; 2FTF alone (which also appears in healthy windows) cannot raise the score much.
        Wb = np.zeros((1, nl))
        for li, (fi, wt, _) in enumerate(per_line):
            if fi == 3:
                Wb[0, li] = wt
        Wb /= max(Wb.sum(), 1e-12)
        self.register_buffer("Wb", torch.tensor(Wb, dtype=torch.float32))
        # 5) head: logits = [TAU, IR, B, OR]
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4); bh[0] = TAU
        Wh[1, 0], Wh[2, 1], Wh[3, 2] = TAU / self.thr      # score in units of its noise threshold
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def envelope_spectrum(self, x):
        y = torch.relu(self.fb(x[..., :WIN]))
        e = self.pool(self.absum(y))[..., :self.L]          # (B, K, L) envelope
        e = e - e.mean(-1, keepdim=True)                    # remove DC (mean rectified level)
        seg = e.unfold(-1, self.Lseg, self.hop)              # (B, K, nseg, Lseg)
        seg = seg - seg.mean(-1, keepdim=True)
        p = torch.fft.rfft(seg * self.hann, dim=-1).abs() ** 2   # fixed DFT = linear projection + modulus
        spec = p.mean(2).sqrt() / self.shape                 # Welch: average power -> amplitude, flattened
        med = spec.index_select(-1, self.bg_idx).median(-1, keepdim=True).values
        return spec / (med + 1e-12)                          # ratio to robust background

    def forward(self, x, return_scores=False):
        r = self.envelope_spectrum(x)                        # (B, K, F)
        B, K, F = r.shape
        H = len(self.slips)
        g = r.index_select(-1, self.idx).view(B, K, H, self.nl, 3).max(-1).values   # (B, K, H, lines)
        ir_or = torch.matmul(g, self.Wm.t())                 # (B, K, H, 2) weighted mean (v1 templates)
        ir_or = ir_or[:, :, self.race_ok]                    # race lines: only slips within +-1 %
        ir_or = ir_or.max(2).values                          # best common slip
        car = (g * self.Mb[0]).max(-1).values                # (B, K, H) strongest BSF-family line
        mod = torch.matmul(g, self.Wb[0])                    # (B, K, H) load-zone-weighted FTF evidence
        b = torch.minimum(car, mod)                          # soft AND: impacts at 2BSF AND cage modulation,
        b = b.max(2).values                                  # ... both at the same slip
        sc = torch.stack([ir_or[..., 0], b, ir_or[..., 1]], -1)   # (B, K, 3) = IR, B, OR
        sc = sc.max(1).values                                # best band (as v1)
        out = self.head(sc)
        return (out, sc) if return_scores else out
