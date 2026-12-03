"""Bearing network iter1 for railway axleboxes (successor of the deployed v1 in t2w_base).

Every weight and threshold below comes from bearing kinematics (t2w_base.fault_orders()), signal-processing
formulas or a stated physical argument. Nothing is fitted to data.

Pipeline (one pass over the whole 4 s window, no chunking):
  Conv1d band-pass bank (+h/-h pairs) -> ReLU -> 1x1 Conv1d (pair sum = |y|, full-wave rectification)
  -> AvgPool1d (low-pass + decimation: envelope at 3000 Hz)
  -> Hann window + DFT magnitude (fixed linear transform, torch.fft) : envelope spectrum, 0.25 Hz resolution
  -> per fault line: peak in a slip-tolerance window / median of a local background window  (scale-free SNR)
  -> log -> Linear (weighted geometric mean over the lines of each class) -> max over bands
  -> logits [Normal, IR, B, OR]; Normal is the constant log(SNR threshold).

Main changes w.r.t. v1 (see REASONING_iter1.md):
  * v1 z-scored the envelope spectrum with LayerNorm(eps=1e-5). At low axle speed the acceleration is small, the
    envelope-spectrum variance (~1e-10) is far below eps, and all z-scores collapse towards 0 -> always Normal.
    iter1 uses a ratio peak / local median, which is invariant to the signal scale.
  * v1 worked on 0.5 s chunks (2 Hz resolution, ~4 shaft revolutions at 500 rpm). iter1 uses the whole 4 s window
    (0.25 Hz resolution), so lines spaced by 1x shaft or by the cage frequency are resolved even at 200 rpm.
  * Templates are built in shaft orders, with IR shaft-rate sidebands and B cage-rate sidebands, and any line that
    falls on a shaft harmonic or on a line of another class is dropped (geometry-independent de-overlapping).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass, FS, TAPS, BANDS

WIN4 = 192000                  # 4 s at 48 kHz (deployed window)
POOL = 16                      # envelope rate 48000/16 = 3000 Hz -> Nyquist 1500 Hz, enough for 3xBPFI+1 (~27.5
                               # orders) at 2000 rpm (~920 Hz) for the usual BPFI range (5-9 orders)
FENV = FS / POOL
SLIP = 0.01                    # rolling-element slip w.r.t. pure kinematics is 1-2 % in lightly loaded bearings and
                               # smaller in a heavily loaded axlebox; plus nominal-speed error -> +-1 % of the line
LOBE_BINS = 2.0                # Hann main-lobe half width is 2 bins: a line spreads +-2 bins around its frequency
BG_ORDERS = 3.0                # local background: +-3 shaft orders around each line. Wide enough that the fault's own
                               # comb (lines every 1x shaft for IR) occupies well under half the bins, so the median
                               # stays on the noise floor; narrow enough to follow the sloping envelope-spectrum floor
NYQ_USE = 0.8                  # use lines only below 0.8 x envelope Nyquist (AvgPool is a soft anti-alias filter)
SNR_THR = 4.0                  # Normal threshold on the (geometric-mean) line SNR, peak/median of the magnitude.
                               # Under Gaussian noise the DFT magnitude is Rayleigh: median = 1.177 sigma,
                               # P(max of ~5 bins > 4 x median = 4.7 sigma) = 5 exp(-4.7^2/2) ~ 1e-4 per line; the
                               # geometric mean over >= 3 lines is far less likely to exceed it. A real spall gives
                               # line SNRs of tens on the envelope spectrum.
TAU = math.log(SNR_THR)        # Normal logit (class scores are mean log-SNR)
EPS_REL = 1e-12                # absolute floor only to avoid log(0) for an all-zero input; no scale dependence


def class_lines():
    """(class, [(shaft order, weight, is_fundamental)]).
    Weights: fundamental 1; 2nd harmonic 0.5; 3rd 0.25 (harmonic amplitude of a finite-width impact train decays and
    its reliability against the floor falls); modulation sidebands 0.5 each (they are the signature that tells IR from
    OR and B from the others, but carry less energy than the carrier)."""
    o = fault_orders()
    bpfi, bpfo, bsf, ftf = o["bpfi"], o["bpfo"], o["bsf"], o["ftf"]
    return {
        # IR: the inner race turns with the axle, the defect enters/leaves the load zone once per revolution ->
        # amplitude modulation at 1x shaft -> sidebands BPFI +- 1.
        "IR": [(bpfi, 1.0, True), (2 * bpfi, 0.5, False), (3 * bpfi, 0.25, False),
               (bpfi - 1.0, 0.5, False), (bpfi + 1.0, 0.5, False)],
        # B: a defective roller strikes both races once per spin -> 2xBSF dominant, BSF from race asymmetry, 4xBSF
        # harmonic; the roller travels with the cage through the load zone -> sidebands 2xBSF +- FTF.
        "B": [(2 * bsf, 1.0, True), (bsf, 0.5, False), (4 * bsf, 0.5, False),
              (2 * bsf - ftf, 0.5, False), (2 * bsf + ftf, 0.5, False)],
        # OR: the outer race is stationary in the load zone -> no modulation, harmonics of BPFO only.
        "OR": [(bpfo, 1.0, True), (2 * bpfo, 0.5, False), (3 * bpfo, 0.25, False)],
    }


class Net(nn.Module):
    def __init__(self, rpm, n=WIN4):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) band-pass bank (same bands and filters as v1): channel 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]                 # torch conv1d is a correlation
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        # 2) relu(+y) + relu(-y) = |y|
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation to the envelope rate
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (n - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        df = FENV / L                                    # envelope-spectrum bin spacing (Hz), 0.25 Hz for 4 s
        nf = L // 2 + 1
        fbin = np.arange(nf) * df

        # 4) line windows and background windows, in bins, from the kinematics and the speed
        lines = class_lines()
        allpos = {c: [m for m, _, _ in v] for c, v in lines.items()}
        tol_of = lambda m: SLIP * m * fr + LOBE_BINS * df          # Hz
        fmax = NYQ_USE * FENV / 2
        sel, H_rows = [], []
        for ci, c in enumerate(["IR", "B", "OR"]):
            for m, wt, fund in lines[c]:
                f0 = m * fr
                tol = tol_of(m)
                if f0 - tol <= 2 * df or f0 > fmax:
                    continue                                     # below DC leakage or above usable envelope band
                # bins of the slip window, minus the Hann main lobes (+-2 bins) of shaft harmonics k x fr: those lines
                # come from unbalance, wheel out-of-round, flats... and are present in healthy axleboxes too
                kc = round(f0 / fr)
                if kc >= 1 and abs(f0 - kc * fr) < LOBE_BINS * df:
                    continue                                     # line sits on a shaft harmonic: indistinguishable
                idx = np.where(np.abs(fbin - f0) <= tol)[0]
                kh = np.round(fbin[idx] / fr)
                idx = idx[(kh < 1) | (np.abs(fbin[idx] - kh * fr) >= LOBE_BINS * df)]
                if len(idx) == 0:
                    continue
                if not fund:
                    # drop a harmonic/sideband that overlaps any line of another class (it would not discriminate)
                    clash = False
                    for c2, pos in allpos.items():
                        if c2 == c:
                            continue
                        for m2 in pos:
                            if abs(m - m2) * fr < tol + tol_of(m2):
                                clash = True
                    if clash:
                        continue
                sel.append((ci, f0, idx, wt))
        self.nl = len(sel)
        S = max(len(idx) for _, _, idx, _ in sel)
        hb = int(round(BG_ORDERS * fr / df))                     # background half width in bins
        pk_idx = np.zeros((self.nl, S), dtype=np.int64)
        bg_idx = np.zeros((self.nl, 2 * hb + 1), dtype=np.int64)
        H = np.zeros((3, self.nl))
        for j, (ci, f0, idx, wt) in enumerate(sel):
            pk_idx[j] = idx[np.minimum(np.arange(S), len(idx) - 1)]          # pad by repetition (max unaffected)
            c0 = int(round(f0 / df))
            c0 = min(max(c0, hb + 1), nf - hb - 1)                           # keep the window inside the spectrum
            bg_idx[j] = np.arange(c0 - hb, c0 + hb + 1)
            H[ci, j] = wt
        # weighted geometric mean: weights of each class normalised to sum 1 (present lines only)
        H = H / np.maximum(H.sum(1, keepdims=True), 1e-12)
        self.register_buffer("pk_idx", torch.tensor(pk_idx))
        self.register_buffer("bg_idx", torch.tensor(bg_idx))
        self.harm = nn.Linear(self.nl, 3, bias=False)
        # 5) head: Normal = TAU (constant), fault classes = their mean log-SNR
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4); bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for mod, v in [(self.fb, w), (self.absum, a), (self.harm, H), (self.head, Wh)]:
                mod.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):           # x: (B, 1, 192000)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))[..., :self.L]       # (B, K, L) envelope per band
        e = (e - e.mean(-1, keepdim=True)) * self.hann
        E = torch.fft.rfft(e, dim=-1).abs()              # envelope spectrum magnitude (B, K, nf)
        B, K, _ = E.shape
        pk = E[..., self.pk_idx].max(-1).values          # (B, K, nl) line peak within slip tolerance
        bg = E[..., self.bg_idx].median(-1).values       # (B, K, nl) local noise floor
        floor = EPS_REL * E.amax(-1, keepdim=True) + 1e-30
        snr = torch.log((pk + floor) / (bg + floor))     # scale-free log SNR per line
        sc = self.harm(snr).max(dim=1).values            # (B, 3): best band for each class
        out = self.head(sc)
        return (out, sc) if return_scores else out
