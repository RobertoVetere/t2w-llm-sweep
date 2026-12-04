"""Axlebox bearing network, iteration 2 (written by reasoning from bearing physics, no fitting).

What changes with respect to v1 (t2w_base.HandNet applied to eight 0.5 s chunks, logits averaged):
  * The whole 4 s window is processed coherently. At axle speeds of a few hundred rpm the fault lines sit at tens of Hz;
    a 0.5 s chunk gives 2 Hz bins (only ~25 bins per shaft order at 200 rpm... and only a few bins per tolerance band),
    so the line energy is smeared and the SNR of a periodic line is sqrt(8) lower than with the full 4 s record.
    Averaging logits of chunks does not recover it (averaging magnitudes is incoherent). 4 s -> 0.25 Hz bins.
  * The envelope is sampled at 3000 Hz (pool 16 instead of 32) so that the third BPFI harmonic is still below Nyquist
    at 2000 rpm (3 * 8.8 * 33.3 Hz = 881 Hz < 1500 Hz).
  * The global z-score (LayerNorm over 5-600 Hz) is replaced by a LOCAL background: each candidate line is divided by
    the median of the envelope spectrum within +-1 shaft order around it. Shaft harmonics, the 1/f-like rise of the
    envelope spectrum at low frequency and broadband impacts (rail joints, which are present in healthy windows) all
    raise a global z-score's denominator or numerator unevenly; a local median is the noise floor right under the line.
  * Score of a class = weighted mean over its harmonics of (peak in tolerance window / local median).
    Normal logit = TAU, a fixed false-alarm threshold derived from Rayleigh statistics (see TAU below).
All fault frequencies come from t2w_base.fault_orders(); geometry and speed are the only machine-specific inputs.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass, FS, TAPS, BANDS

WIN = 192000                    # 4 s at 48 kHz: the deployed window
POOL = 16                       # envelope sample rate 48000/16 = 3000 Hz, Nyquist 1500 Hz > 3*BPFI at 2000 rpm
FENV = FS / POOL
# Speed / slip tolerance: rolling elements slip 1-2 % against the cage and the reported rpm is not exact, so a fault
# line can sit ~1 % away from its kinematic frequency; plus 1.5 bins for the leakage of the Hann window main lobe.
SLIP = 0.01
LEAK_BINS = 1.5
# Background window half-width in shaft orders: one order is wide enough to hold many noise bins (>= ~13 bins at
# 200 rpm with 0.25 Hz bins) and narrow enough that the envelope-spectrum floor is locally flat.
BG_ORDERS = 1.0
# Decision threshold. For a noise-only envelope spectrum, bin magnitudes are Rayleigh distributed; the ratio r of a bin
# to the Rayleigh median exceeds k with probability exp(-(k*sqrt(2 ln2))^2/2) = 2^(-k^2). With k = 4 a single bin has
# P = 2^-16 ~ 1.5e-5; we take the max over ~7 bins per harmonic, 5 bands and 3 classes (~100-300 tries) and then a
# weighted MEAN over harmonics, so the false-alarm rate per window stays well below 1e-3. Healthy windows on this line
# show isolated peaks of 2-3.5x the median (consistent with that statistics), never a family of them.
TAU = 4.0
# Hann main-lobe half-width in bins: two lines closer than this (plus the slip of the bearing line) cannot be resolved.
MAINLOBE_BINS = 2.0
CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """(class -> [(multiple of shaft speed, weight)]), from bearing kinematics.
    OR: stationary outer ring, defect fixed in the load zone -> pure BPFO harmonic series, no modulation. Only BPFO and
        2xBPFO: 3xBPFO lies within ~0.5 % of the IR sideband 2xBPFI+1x for this geometry (BPFO+BPFI = NB), so it would
        let an inner-race fault raise the OR score.
    IR: defect rotates with the shaft through the load zone -> BPFI and its harmonic plus +-1x sidebands (half weight,
        they carry the load-zone amplitude modulation). Same harmonics as v1 to preserve its behaviour.
    B : a roller defect hits both races once per spin -> 2xBSF dominant, 4xBSF, BSF itself (half weight). Same as v1.
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        self.K = K
        fr = rpm / 60.0
        # 1) band-pass filter bank (structural resonances excited by the impacts), pairs +h/-h as in v1
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y|: rectification
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at 3000 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # Hann window (sidelobes -31 dB so shaft lines do not leak into fault bins); DFT of the whole 4 s envelope
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        freqs = np.fft.rfftfreq(L, 1.0 / FENV)
        df = freqs[1]
        nyq = freqs[-1]
        # 4) for each (class, harmonic): indices of the tolerance window (peak search) and of the background window
        tpl = templates()
        bg_half = BG_ORDERS * fr
        pk_idx, bg_idx, cls_of, wts, raw = [], [], [], [], []
        for c, name in enumerate(["IR", "B", "OR"]):
            for mult, wt in tpl[name]:
                f0 = mult * fr
                # a harmonic is only usable if it and its background window are inside the envelope band and above
                # the DC/drift region (2 bins); otherwise its weight is zero (formula, not a choice per case)
                if f0 - bg_half < 2 * df or f0 + bg_half > 0.9 * nyq:
                    continue
                tol = SLIP * f0 + LEAK_BINS * df
                # Iteration 2: shaft-harmonic collision rule. The envelope spectrum of a railway axlebox carries lines
                # at integer multiples k*fr of the axle speed that have nothing to do with the bearing: wheel flats and
                # out-of-round (polygonal) wheels hit the rail once (or n times) per wheel turn, the axle is unbalanced,
                # and the healthy windows of this axlebox show 1x and 3x lines up to ~6x the local floor. A rpm reading
                # error moves both families together (they are both multiples of fr), so only the rolling-element slip
                # (SLIP * f0) and the window leakage separate a bearing line from k*fr. If the main lobe of the nearest
                # integer harmonic (+-MAINLOBE_BINS) reaches into this harmonic's peak-search window (+-tol), the max in
                # that window would read the wheel/shaft line, so this harmonic cannot tell a bearing defect from a
                # wheel defect and gets weight zero (not diagnostic at this speed). Formula, per speed/geometry.
                k_near = round(mult)
                if k_near >= 1 and abs(mult - k_near) * fr <= tol + MAINLOBE_BINS * df:
                    wt_eff = 0.0
                else:
                    wt_eff = wt
                pk = np.where(np.abs(freqs - f0) <= tol)[0]
                bg = np.where(np.abs(freqs - f0) <= bg_half)[0]
                pk_idx.append(pk); bg_idx.append(bg); cls_of.append(c); wts.append(wt_eff); raw.append(wt)
        P = max(len(p) for p in pk_idx)
        Q = max(len(b) for b in bg_idx)
        # pad by repeating the last index (does not change a max; changes a median by < 1 bin of the window)
        pad = lambda v, n: np.concatenate([v, np.repeat(v[-1], n - len(v))])
        self.register_buffer("pk_idx", torch.tensor(np.stack([pad(p, P) for p in pk_idx]), dtype=torch.long))
        self.register_buffer("bg_idx", torch.tensor(np.stack([pad(b, Q) for b in bg_idx]), dtype=torch.long))
        # 5) harmonic weights -> class scores: weighted mean per class (weights normalised to sum 1 per class)
        H = np.zeros((3, len(wts)))
        for j, (c, wt) in enumerate(zip(cls_of, wts)):
            H[c, j] = wt
        # if EVERY usable harmonic of a class collides with a shaft harmonic, removing them all would make the class
        # undetectable; then keep the original weights (a defect must still be reported, at the cost of selectivity)
        for c in range(3):
            if H[c].sum() == 0:
                for j, (cj, wt) in enumerate(zip(cls_of, raw)):
                    if cj == c:
                        H[c, j] = wt
        H = H / np.maximum(H.sum(1, keepdims=True), 1e-12)
        self.harm = nn.Linear(len(wts), 3, bias=False)
        # 6) head: Normal = TAU constant, fault classes = their score
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        x = x[:, :, :WIN]
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                         # (B, K, L) envelope per band
        e = e - e.mean(-1, keepdim=True)                     # remove DC (mean envelope level)
        S = torch.fft.rfft(e * self.hann, dim=-1).abs()      # envelope spectrum, 0.25 Hz bins (fixed linear map + |.|)
        pk = S[..., self.pk_idx].max(-1).values              # (B, K, nh) line height within tolerance
        bg = S[..., self.bg_idx].median(-1).values           # (B, K, nh) local noise floor
        r = pk / (bg + 1e-12)                                # line-to-floor ratio (scale invariant)
        sc = self.harm(r)                                    # (B, K, 3) weighted mean over harmonics
        return sc.max(dim=1).values                          # best band (resonance unknown a priori)

    def forward(self, x):
        return self.head(self.scores(x))
