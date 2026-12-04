"""Bearing network iter2 for the railway axlebox (4 s windows, 48 kHz, input (B, 1, 192000), logits Normal/IR/B/OR).

Every weight is set from bearing physics (envelope analysis) and from the geometry in t2w_base; nothing is fitted.

iter2 (see REASONING_iter2.md) keeps everything of iter1 and adds one thing:
  6. Speed-uncertainty search. On a railway vehicle the axle speed handed to the network is normally derived from
     the vehicle speed and a nominal wheel diameter; wheel wear (e.g. 920 -> 840 mm) and odometry make it wrong by
     a few percent. iter1 looked for every line only within +-1.5 % of rpm-based frequencies, so a 2 % speed error
     made the IR fault of case 0 vanish and a 4-6 % error turned it into OR or B (its 1x sideband comb then falls
     on BPFO / 2xBSF windows). All lines of all families share ONE shaft speed, so iter2 evaluates the whole
     template set under a small set of speed hypotheses s * rpm (s = 1 +- k * step) and keeps, for every class,
     the hypothesis that explains it best. The noise reference of each line is widened to the number of bins its
     window sweeps over all hypotheses, so the threshold keeps its meaning (no extra false alarms on noise).

What changed in iter1 with respect to v1 (see REASONING_iter1.md):
  1. v1 normalised the envelope spectrum with LayerNorm(eps=1e-5). Its spectrum values are ~1e-4 on this
     accelerometer, so the variance (~1e-8) is swamped by eps and every z-score collapses to < 1: v1 can never
     reach its threshold TAU = 3 on this sensor. iter1 normalises each line by the median of the envelope
     spectrum (a scale-free SNR), so the decision no longer depends on sensor gain or units.
  2. v1 worked on 0.5 s chunks (2 Hz resolution, envelope grid starting at 5 Hz). At a few hundred rpm the
     shaft is 3-8 Hz, so fault lines and their 1x sidebands are only a few bins apart and the cage (FTF) and
     low harmonics fall below the grid. iter1 uses the whole 4 s window (0.25 Hz resolution, coherent gain
     sqrt(8) for periodic lines) and a frequency axis expressed in orders of the shaft speed.
  3. The IR template includes the 1x sidebands (the inner race rotates through the load zone, so the
     impacts are amplitude-modulated at shaft speed) and the B template includes FTF sidebands (the
     rolling element is carried by the cage through the load zone).
  4. Template lines that coincide with a line of another condition (other fault families with their
     sidebands/harmonics, or shaft harmonics 1x-5x) are given weight 0, because they cannot discriminate.
     With v1's template and this bearing, 3xBPFO lands on 2xBPFI+1x and 4xBSF on BPFI+2x.
  5. Each line is compared with the SNR its search window reaches on pure noise (Rayleigh statistics), so
     the threshold means the same thing at 200 rpm (narrow windows) and at 2000 rpm (wide windows).
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders, BANDS, TAPS, FS, bandpass

WIN_DEPLOY = 192000
# Envelope decimation: AvgPool of 16 -> 3000 Hz envelope (Nyquist 1500 Hz). The highest line used is
# about 2*BPFI+1 orders (< 30 orders for bearings with up to ~25 rollers); at 2000 rpm that is < 1000 Hz
# < 1500 Hz, so the decimation never aliases a fault line, and the 16-sample boxcar attenuates 1000 Hz
# by ~2 dB, the same factor for a line and for its local floor (the SNR is unaffected).
POOL = 16
FENV = FS / POOL

# Relative tolerance on line position. Lines tied to the races (IR, OR) move only with cage slip
# (typically < 1 %) plus the speed-measurement error (~0.5 %): 1.5 %. The rolling-element spin (BSF)
# slips more because the roller also skids about its own axis: 3 %. One extra FFT bin is added for the
# +-0.5 bin quantisation of the peak position.
REL_TOL_RACE = 0.015
REL_TOL_ROLL = 0.03

# Speed uncertainty (iter2). Axle rpm on rolling stock comes from vehicle speed / nominal wheel diameter: a wheel
# worn from 920 to 840 mm (typical new-to-scrap range) changes the true rpm by +-4.5 % around the mid diameter, and
# GPS/odometry adds ~0.5 %. SPEED_UNC = 5 % covers both. The hypothesis step equals the race tolerance REL_TOL_RACE:
# each line window is +-REL_TOL_RACE wide, so with that step consecutive hypotheses overlap by half a window and any
# true speed in the range falls within +-step/2 of a hypothesis, leaving >= half of the slip tolerance intact.
SPEED_UNC = 0.05
SPEED_STEP = 0.015

# Decision threshold on the class evidence. Each line's evidence is log(line SNR / k50(n)), clipped at 0,
# where k50(n) is the SNR that the max of its n search bins reaches on pure noise half of the time
# (noise_max_median). The class evidence is the weighted mean over its lines. A class is declared when its
# lines stand on average 2x above that noise level (about 4x the floor for typical 5-20 bin windows), i.e.
# EV_T = ln 2. On Gaussian noise one line needs > 4x the floor to reach 2x k50 at all:
# P = n * exp(-ln2 * 16) ~ 1e-4 per line, and a whole family has to rise together to pass the threshold,
# so false alarms on noise are far below 1e-4 per window; an envelope family at 4x the floor is the classical
# "clearly visible" criterion of envelope analysis.
EV_T = math.log(2.0)
# Logit scale: one unit of logit per e-fold of line SNR above the noise level (natural log domain).
GAIN = 1.0


def templates(o):
    """(class, [(order of shaft speed, weight, relative tolerance)]).

    IR: BPFI and its 1x sidebands (load-zone modulation, the inner ring turns with the shaft) and 2xBPFI.
        The carrier gets weight 1; each first-order sideband 0.5 (each carries roughly half of the modulated
        energy); 2xBPFI 0.5 (impacts are short so the 2nd harmonic is strong but less than the fundamental).
    B:  2xBSF is the main line (a damaged roller hits both races once per spin turn); BSF itself
        is 0.5 (only one race contact dominant when the defect is asymmetric); 2xBSF +- FTF are the cage
        modulation sidebands (roller carried through the load zone at cage speed): 0.25 each;
        4xBSF 0.5 (second harmonic of the impact rate).
    OR: the outer race is fixed and in the load zone, so no modulation: BPFO 1, 2xBPFO 0.75, 3xBPFO 0.5
        (harmonic series of a periodic impact train decaying slowly).
    The first line of each class is its primary line.
    """
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    R, Q = REL_TOL_RACE, REL_TOL_ROLL
    return {
        "IR": [(bpfi, 1.0, R), (bpfi - 1, 0.5, R), (bpfi + 1, 0.5, R), (2 * bpfi, 0.5, R)],
        "B": [(2 * bsf, 1.0, Q), (bsf, 0.5, Q), (2 * bsf - ftf, 0.25, Q), (2 * bsf + ftf, 0.25, Q),
              (4 * bsf, 0.5, Q)],
        "OR": [(bpfo, 1.0, R), (2 * bpfo, 0.75, R), (3 * bpfo, 0.5, R)],
    }


def foreign_lines(o):
    """Lines that a *different* condition puts into the envelope spectrum, per class (order, rel. tolerance).

    A template line that coincides with one of these cannot tell the classes apart, so it is given weight 0
    (geometric coincidences such as BPFI + BPFO = NB make e.g. 3xBPFO fall on 2xBPFI+1 for some bearings).
    IR: k*BPFI +- m*1x, k = 1, 2, m = 0..3 (an inner-race fault in the load zone shows up to ~3 sideband
        pairs). OR: k*BPFO, k = 1..4. B: BSF, 2BSF, 4BSF, 2BSF +- FTF.
    Shaft: m*1x, m = 1..5 (unbalance, misalignment, looseness, wheel out-of-round, and the load-zone
        modulation of any race fault; their tolerance is only the speed-measurement error, 0.5 %).
    """
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    R, Q = REL_TOL_RACE, REL_TOL_ROLL
    return {
        "IR": [(k * bpfi + m, R) for k in (1, 2) for m in (-3, -2, -1, 0, 1, 2, 3)],
        "OR": [(k * bpfo, R) for k in (1, 2, 3, 4)],
        "B": [(bsf, Q), (2 * bsf, Q), (4 * bsf, Q), (2 * bsf - ftf, Q), (2 * bsf + ftf, Q)],
        "shaft": [(m, 0.005) for m in (1, 2, 3, 4, 5)],
    }


def noise_max_median(n):
    """Median of the max of n independent Rayleigh bins, in units of the Rayleigh median.

    |X|/median is Rayleigh with P(>k) = exp(-ln2 k^2), so P(max of n < k) = (1 - exp(-ln2 k^2))^n = 1/2
    gives k = sqrt(-ln(1 - 2^(-1/n)) / ln2). This is the SNR a line reaches on pure noise just because its
    search window has n bins; it is subtracted so wide (high-speed) and narrow (low-speed) windows are
    judged on the same footing.
    """
    return math.sqrt(-math.log(1.0 - 0.5 ** (1.0 / n)) / math.log(2.0))


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) Band-pass filter bank (same physics as v1: excite the structural resonances 1-22 kHz where
        #    the impacts of a defect ring; the envelope of each band carries the impact repetition rate).
        self.fb = nn.Conv1d(1, K, TAPS, bias=False)
        w = np.zeros((K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            w[k, 0] = bandpass(lo, hi)[::-1]        # conv1d is correlation
        # 2) Rectify (|y|) + boxcar low-pass and decimation -> envelope at 3000 Hz.
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN_DEPLOY - TAPS + 1) // POOL
        self.L = L
        df = FENV / L                               # envelope-spectrum resolution, ~0.25 Hz
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        nbin = L // 2 + 1
        # 3) Line gathering: for every template line, the bins inside its tolerance window; the max over
        #    them is the line amplitude (the peak may sit anywhere within the slip tolerance).
        o = fault_orders()
        tpl = templates(o)
        kmax = int(math.ceil(SPEED_UNC / SPEED_STEP - 1e-9))
        self.speeds = [1.0 + k * SPEED_STEP for k in range(-kmax, kmax + 1)]   # speed hypotheses s
        frn = foreign_lines(o)
        dord = df / fr                               # one FFT bin expressed in orders
        idx_list, line_cls, line_w, line_b = [], [], [], []
        max_order = 0.0
        self.line_info = []
        for c, name in enumerate(["IR", "B", "OR"]):
            lines = []
            for q, (order, wt, rel) in enumerate(tpl[name]):
                # Coincidence with a line of another condition (both tolerance windows + one bin each):
                # such a line cannot discriminate, weight 0. The primary line (q = 0) is always kept.
                clash = any(abs(order - fo) < rel * order + fr_ * fo + 2 * dord
                            for other, fl in frn.items() if other != name for fo, fr_ in fl)
                if q > 0 and clash:
                    wt = 0.0
                lines.append((order, wt, rel))
            ws = sum(wt for _, wt, _ in lines)
            for order, wt, rel in lines:
                win = []
                for sp in self.speeds:
                    f0 = order * fr * sp
                    tol = rel * f0 + df             # slip tolerance + one bin of quantisation
                    lo = max(1, int(math.floor((f0 - tol) / df)))
                    hi = min(nbin - 1, int(math.ceil((f0 + tol) / df)))
                    win.append(np.arange(lo, hi + 1))
                idx_list.append(win)
                line_cls.append(c)
                line_w.append(wt / ws)              # weights normalised per class -> weighted mean
                # Noise level of this line: its peak may be anywhere in the bins swept by all speed hypotheses
                # (the union of its windows), so k50 is taken for that many bins. This is conservative (the
                # lines of a family move together), so the false-alarm rate on noise is not raised by the search.
                nu = len(np.unique(np.concatenate(win)))
                line_b.append(math.log(noise_max_median(nu)))
                max_order = max(max_order, order * self.speeds[-1])
                self.line_info.append((name, round(order, 3), round(wt / ws, 3)))
        self.register_buffer("lbias", torch.tensor(line_b, dtype=torch.float32))
        M = len(self.speeds)
        S = max(len(ii) for win in idx_list for ii in win)
        G = np.zeros((M, len(idx_list), S), dtype=np.int64)
        for j, win in enumerate(idx_list):
            for m, ii in enumerate(win):
                G[m, j] = np.concatenate([ii, np.full(S - len(ii), ii[-1])])  # pad by repeating (max unaffected)
        self.register_buffer("gidx", torch.tensor(G))           # (M hypotheses, lines, S bins)
        # Class aggregation matrix: logit evidence = weighted mean of log SNR over the class's lines.
        H = np.zeros((3, len(idx_list)))
        for j, (c, wt) in enumerate(zip(line_cls, line_w)):
            H[c, j] = wt
        self.harm = nn.Linear(len(idx_list), 3, bias=False)
        # 4) Noise floor: median of the envelope spectrum between 0.5 orders and 1.5 orders above the highest
        #    template line. For a band-passed random signal the envelope spectrum is flat at frequencies far
        #    below the band width (>= 2 kHz here), so one median over this range is the floor seen by every
        #    line; the median ignores the few dozen bins occupied by real lines. The range is in orders, so
        #    it follows the speed from 200 to 2000 rpm.
        flo = max(1, int(math.floor(0.5 * fr / df)))
        fhi = min(nbin - 1, int(math.ceil((max_order + 1.5) * fr / df)))
        self.flo, self.fhi = flo, fhi
        # 5) Head: Normal logit = 0; fault logit = GAIN * (class evidence - EV_T).
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        for c in range(3):
            Wh[c + 1, c] = GAIN
            bh[c + 1] = -GAIN * EV_T
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.harm.weight.copy_(torch.tensor(H, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        B = x.shape[0]
        x = x[:, :, :WIN_DEPLOY].float()
        e = self.pool(torch.abs(self.fb(x)))                    # (B, K, L) envelopes
        e = e - e.mean(-1, keepdim=True)                        # remove DC (mean envelope level)
        E = torch.fft.rfft(e * self.hann, dim=-1).abs()         # envelope spectrum (fixed DFT layer)
        floor = E[:, :, self.flo:self.fhi + 1].median(-1, keepdim=True).values
        snr = E / (floor + 1e-30)                               # scale-free: sensor gain cancels
        g = snr[:, :, self.gidx].max(-1).values                 # (B, K, M, nlines) line SNRs per speed hypothesis
        ev = torch.relu(torch.log(g + 1e-30) - self.lbias)      # evidence above the noise max; never negative
        sc = self.harm(ev)                                      # (B, K, M, 3) class evidence per band and speed
        sc = sc.max(dim=2).values                               # speed hypothesis that best explains each class
        return sc.max(dim=1).values                             # best resonance band

    def forward(self, x):
        return self.head(self.scores(x))
