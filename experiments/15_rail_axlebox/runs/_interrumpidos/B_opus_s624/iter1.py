"""Axlebox bearing network, iteration 1 (written by reasoning from v1 in t2w_base; no fitting).

Pipeline (one 4 s window, 48 kHz, x: (B, 1, 192000)):
  Conv1d band-pass bank (v1 filters, pairs +h/-h) -> ReLU -> 1x1 sum of pairs (= |y|, rectification)
  -> AvgPool1d(16)               : low-pass + decimate, envelope sampled at 3000 Hz
  -> mean removal, Hann, |rFFT|  : envelope spectrum of the WHOLE 4 s window (0.25 Hz bins)
  -> divide by a running median  : line-to-local-floor ratio r (dimensionless SNR of each envelope line)
  -> max of r in a tolerance window around every fault line (one-hot gather + max, as in v1)
  -> weighted sums of harmonics per class and band -> pooling over bands -> head with "explaining away"
  -> logits [Normal, IR, B, OR]

What changed with respect to v1 (see REASONING_iter1.md):
  1. The whole 4 s window is analysed at once instead of eight 0.5 s chunks. At axle speeds of a few hundred rpm the
     fault lines are a few Hz to some tens of Hz apart; a 0.5 s chunk has 2 Hz bins and cannot resolve the cage line
     (FTF = 3.4 Hz at 500 rpm, 1.4 Hz at 200 rpm) nor separate sidebands spaced by FTF. 4 s gives 0.25 Hz bins.
  2. The z-score over the whole 5-600 Hz grid (LayerNorm) is replaced by a ratio to the LOCAL median floor (+-1 shaft
     order). The envelope spectrum floor is far from flat over a decade of frequency, so a global z-score both hides
     low-frequency lines and inflates high-frequency ones.
  3. New rolling-element evidence: cage-rate modulation. A damaged roller is carried by the cage and enters the load
     zone once per cage revolution, so its impacts are amplitude-modulated at FTF: the envelope spectrum shows FTF and
     2xFTF. Neither a stationary outer-race defect (constant load in the load zone) nor an inner-race defect (modulated
     at 1x shaft) produces this. Impacts are broadband, so a real defect shows the modulation in at least two bands;
     a low-frequency structural/cage-speed modulation of a healthy bearing only shows in the lowest carrier band.
  4. Explaining away: when strong cage modulation is present, BPFO-rate lines are attributed to the damaged roller
     (each roller pass through the sensor's load zone is altered by the damaged roller) and the OR logit is reduced
     by the excess of cage evidence over the decision threshold. A genuine outer-race fault has no cage modulation, so
     its OR logit is untouched.
Fault frequencies always come from t2w_base.fault_orders() (geometry NB, DBALL, DPITCH, ANG), never hard-coded.
"""
import math
import numpy as np
import torch
import torch.nn as nn

import t2w_base as tb
from t2w_base import fault_orders, bandpass, BANDS, TAPS, FS

WIN4 = 192000            # 4 s at 48 kHz (deployed window)
POOL = 16                # envelope rate 48000/16 = 3000 Hz -> Nyquist 1500 Hz > 3*BPFI at 2000 rpm (~880 Hz)
FENV = FS / POOL

# Tolerances around a predicted line (fraction of the line frequency) plus one FFT bin (resolution).
# Race lines (BPFO, BPFI) are kinematic up to ~1 % (speed reading, contact angle under load) -> 1 % as in v1.
# Cage and roller-spin lines additionally suffer roller/cage slip (typically 1-2 %) -> 2 %.
REL_RACE = 0.01
REL_SLIP = 0.02

# Running-median floor half-width: +-1 shaft order. Wide enough (8 bins at 200 rpm... 267 bins at 2000 rpm, always
# much wider than a line, ~3 bins) that a few fault lines cannot lift the median, narrow enough that the floor
# follows the 1/f-like slope of the envelope spectrum.
FLOOR_ORDERS = 1.0

# Decision threshold in units of line-to-floor ratio r. For pure noise the envelope-spectrum magnitude is Rayleigh
# distributed, so P(r > t) = 2**(-t**2) per bin (r = amplitude / median). With ~5 bins per tolerance window,
# ~5 lines per class and 5 bands (~150 bins examined per class), t = 4 gives 150 * 2**-16 ~ 2e-3 per window
# even for a single line; class evidences are means over several lines, so the actual false-alarm rate is lower.
TAU = 4.0

# The cage evidence of a defect must appear in at least NBAND_CAGE bands (2nd largest band value is used):
# an impact excites the structure over a broad spectrum (several kHz), so it spans at least two adjacent bands of the
# bank; a healthy-bearing low-frequency modulation lives only in the lowest band.
NBAND_CAGE = 2

CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """(class, [(multiple of shaft speed, weight, relative tolerance)]) — all from fault_orders()."""
    o = fault_orders()
    return {
        # v1 templates for IR and OR kept (their behaviour must be preserved).
        "IR": [(o["bpfi"], 1.0, REL_RACE), (3 * o["bpfi"], 1.0, REL_RACE),
               (o["bpfi"] - 1, 0.5, REL_RACE), (o["bpfi"] + 1, 0.5, REL_RACE)],     # 1x sidebands: IR rotates
        "OR": [(o["bpfo"], 1.0, REL_RACE), (2 * o["bpfo"], 1.0, REL_RACE)],
        # v1 roller-spin template: a roller defect hits both races once per spin -> 2xBSF dominant, BSF weaker.
        "B": [(2 * o["bsf"], 1.0, REL_SLIP), (4 * o["bsf"], 1.0, REL_SLIP), (o["bsf"], 0.5, REL_SLIP)],
        # New: cage-rate modulation of a defect carried by the cage (FTF and its 2nd harmonic, equal weight because
        # the load-zone passage is a short window per revolution -> rich in harmonics).
        "CAGE": [(o["ftf"], 1.0, REL_SLIP), (2 * o["ftf"], 1.0, REL_SLIP)],
    }


class Net(nn.Module):
    def __init__(self, rpm, n_samples=WIN4):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) band-pass bank, identical to v1 (pairs +h / -h so that ReLU + sum = |y|)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

        # 2) envelope-spectrum geometry for the deployed window length
        L = (n_samples - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.hann_window(L, periodic=False))
        f = np.fft.rfftfreq(L, 1.0 / FENV)
        df = f[1]
        self.wfl = max(2, int(round(FLOOR_ORDERS * fr / df)))       # floor half-width in bins

        # 3) line windows -> one-hot gather (S slots per line, padded by repetition as in v1)
        tpl = templates()
        self.groups = ["IR", "B", "OR", "CAGE"]
        slots, gw = [], []
        for g in self.groups:
            ww = []
            for mult, wt, rel in tpl[g]:
                f0 = mult * fr
                tol = rel * f0 + df                                   # slip/kinematic tolerance + 1 bin
                idx = np.where((np.abs(f - f0) <= tol) & (f > 0))[0]
                if len(idx) == 0:                                    # line beyond Nyquist: point at nearest bin
                    idx = np.array([int(np.argmin(np.abs(f - f0)))])
                slots.append(idx)
                ww.append(wt)
            gw.append(np.array(ww) / np.sum(ww))                     # weighted MEAN of line ratios
        S = max(len(s) for s in slots)
        self.S, self.nl = S, len(slots)
        G = np.zeros((len(slots) * S,), dtype=np.int64)
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q] = idx[min(q, len(idx) - 1)]
        self.register_buffer("gidx", torch.tensor(G))
        H = np.zeros((len(self.groups), len(slots)))
        s = 0
        for c, ww in enumerate(gw):
            H[c, s:s + len(ww)] = ww
            s += len(ww)
        self.harm = nn.Linear(len(slots), len(self.groups), bias=False)
        with torch.no_grad():
            self.harm.weight.copy_(torch.tensor(H, dtype=torch.float32))
        self.harm.weight.requires_grad_(False)

    # --- helpers -------------------------------------------------------------------------------------------------
    def envelope_ratio(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                                  # (B, K, L) envelope at 3000 Hz
        e = e[..., : self.L]
        e = e - e.mean(-1, keepdim=True)
        A = torch.fft.rfft(e * self.hann).abs()                       # envelope spectrum
        W = self.wfl
        Ap = nn.functional.pad(A, (W, W), mode="replicate")
        floor = Ap.unfold(-1, 2 * W + 1, 1).median(-1).values         # local noise floor
        return A / floor.clamp_min(1e-20)                             # guard only against an all-zero input

    def scores(self, x):
        r = self.envelope_ratio(x)                                    # (B, K, F)
        B, K, _ = r.shape
        g = r[..., self.gidx].view(B, K, self.nl, self.S).max(-1).values   # best bin in each tolerance window
        ev = self.harm(g)                                             # (B, K, 4): IR, B-spin, OR, CAGE per band
        best = ev.max(dim=1).values                                   # v1: best band (impact resonance band)
        # cage modulation must be present in >= NBAND_CAGE bands (broadband impacts): k-th largest band value
        cage = ev[..., 3].topk(NBAND_CAGE, dim=1).values[:, -1]
        return best[:, 0], best[:, 1], best[:, 2], cage

    def forward(self, x):
        ir, bspin, orr, cage = self.scores(x)
        normal = torch.full_like(ir, TAU)                             # Normal = constant threshold (as in v1)
        # Rolling element: either roller-spin lines (v1) or cage-rate modulation of a travelling defect.
        b = torch.maximum(bspin, cage)
        # Explaining away: cage-modulated impacts cannot come from a stationary outer race; the excess of cage
        # evidence above the decision threshold is removed from the OR evidence (zero for a genuine OR fault,
        # whose impacts are not cage modulated). Unit weight: both are line-to-floor ratios on the same scale.
        o = orr - torch.relu(cage - TAU)
        return torch.stack([normal, ir, b, o], dim=1)
