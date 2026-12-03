"""Iteration 1 of the axlebox bearing network (hand-written weights, no training).

Changes with respect to the deployed v1 (see REASONING_iter1.md):
  1. The envelope spectrum is computed over the WHOLE 4 s window (0.25 Hz bins) instead of eight 0.5 s chunks
     (2 Hz bins).  At axle speeds of 200-2000 rpm the cage frequency is 1.4-14 Hz: with 2 Hz bins it is not even
     separable from DC, and v1's grid started at 5 Hz.
  2. All frequencies are handled in shaft ORDERS (taken from t2w_base.fault_orders()) times rpm/60, the grid is
     the native DFT grid, so nothing depends on the old 1800 rpm motor.
  3. Each spectral line is measured as a ratio to the MEDIAN of the envelope spectrum of the same band (robust
     background: a few strong fault lines do not inflate it, unlike v1's mean/std z-score).
  4. Rolling-element class gets a second, physically standard signature: cage-rate modulation (FTF, 2 FTF).
     A damaged roller travels with the cage, so its impacts (and the load-zone modulation of the roller-pass
     train it disturbs) repeat once per cage revolution.
  5. Because BPFO = NB * FTF exactly, a train that repeats once per cage revolution also has a line at BPFO.
     When a cage-rate line is present beyond noise, the BPFO evidence is explained away by that amount: an
     outer-race defect is stationary in the load zone, hit identically by every roller, so it produces no
     line at FTF.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders

FS = 48000                      # sampling rate of the axlebox accelerometer (Hz)
TAPS = 255                      # FIR length as in v1 (transition width ~ FS/TAPS*3 ~ 0.56 kHz, < lowest band edge)
POOL = 16                       # envelope sample rate 48000/16 = 3000 Hz -> Nyquist 1500 Hz, above the highest
                                # line used (3*BPFI ~ 26.4 orders = 881 Hz at 2000 rpm)
# Same resonance bands as v1: a structural resonance of the housing excited by the impacts lies in one of them;
# we do not know which in advance, so every band is analysed and the best one is kept (max over bands).
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]

# Decision level in units of "line height / median of the envelope spectrum".  For band-limited noise the
# envelope-spectrum magnitude is Rayleigh distributed; a bin exceeds k x median with probability 2^(-k^2)
# (median of Rayleigh = sigma*sqrt(2 ln 2)).  A family score is the weighted MEAN of 2-4 lines, so noise reaching
# 4 needs e.g. lines at 5 and 3 together: probability ~ 2^-25 * 2^-9 per band, negligible even after the
# search over windows, bands and families.  A single isolated line at 3 (p = 2^-9 ~ 0.002 per bin, which
# happens somewhere among hundreds of bins) cannot reach it.
TAU = 4.0

# Search tolerance around each predicted line: rolling elements and cage slip 1-2 % with respect to the
# kinematic values, and the rpm reading has its own error, so +-1.5 % of the line frequency, plus 1 DFT bin
# for scalloping (a line between two bins).
SLIP = 0.015
CLASSES = ["Normal", "IR", "B", "OR"]


def bandpass(lo, hi, n=TAPS):
    """Windowed-sinc band-pass, unit energy (same design as v1)."""
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())


def families():
    """(name, [(shaft order, weight)]).  Orders come only from fault_orders(); weights are physical priorities:
    1.0 for the lines a defect of that kind is known to produce most strongly, 0.5 for weaker ones."""
    o = fault_orders()
    return {
        # inner race: BPFI and its 3rd harmonic (as v1), plus +-1x sidebands (defect rotates with the shaft
        # through the load zone -> amplitude modulation at shaft speed)
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # rolling element, spin signature: the defect hits both races once per roller revolution -> 2*BSF
        # dominant, its harmonic 4*BSF, and BSF itself weaker (asymmetry between the two contacts)
        "B_spin": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # rolling element, cage signature: the damaged roller travels with the cage and enters the load zone
        # once per cage revolution -> lines at FTF and 2*FTF (the impulses are short compared with a cage
        # period, so the 2nd harmonic is present but weaker)
        "B_cage": [(o["ftf"], 1.0), (2 * o["ftf"], 0.5)],
        # outer race (stationary defect in the load zone): BPFO and 2*BPFO (as v1)
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


FAM_ORDER = ["IR", "B_spin", "B_cage", "OR"]


class Net(nn.Module):
    def __init__(self, rpm, n_samples=192000):
        super().__init__()
        fr = rpm / 60.0                                   # shaft rotation frequency (Hz)
        K = len(BANDS)
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k; ReLU then pair sum = |band-passed signal| (rectifier)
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
        # 2) low-pass + decimation of the rectified signal -> envelope at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

        # 3) DFT grid of the whole window (4 s -> 0.25 Hz bins)
        L = (n_samples - TAPS + 1) // POOL
        self.L = L
        fenv = FS / POOL
        df = fenv / L                                      # bin width (Hz)
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        nbin = L // 2 + 1

        fam = families()
        # background band for the median: from half the lowest line (FTF/2, so the cage line has noise bins
        # below it) to one shaft order above the highest line; bins below 2 df are excluded (Hann leakage of DC)
        all_orders = [m for f in fam.values() for m, _ in f]
        lo_bin = max(int(math.floor(0.5 * min(all_orders) * fr / df)), 2)
        hi_bin = min(int(math.ceil((max(all_orders) + 1.0) * fr / df)), nbin - 1)
        self.lo_bin, self.hi_bin = lo_bin, hi_bin

        # 4) for every line: indices of the bins inside its tolerance window (padded by repetition, as in v1)
        win_idx, win_w, fam_of = [], [], []
        for c, name in enumerate(FAM_ORDER):
            tot = sum(wt for _, wt in fam[name])
            for mult, wt in fam[name]:
                f0 = mult * fr
                tol = SLIP * f0 + df
                idx = [i for i in range(nbin) if abs(i * df - f0) <= tol]
                if not idx:
                    idx = [min(int(round(f0 / df)), nbin - 1)]
                win_idx.append(idx)
                win_w.append(wt / tot)                    # weighted mean of the lines of a family
                fam_of.append(c)
        S = max(len(i) for i in win_idx)
        idx_mat = np.array([[i[min(q, len(i) - 1)] for q in range(S)] for i in win_idx])
        self.register_buffer("idx", torch.tensor(idx_mat, dtype=torch.long))      # (n_lines, S)
        M = np.zeros((len(FAM_ORDER), len(win_idx)))
        for j, (c, wt) in enumerate(zip(fam_of, win_w)):
            M[c, j] = wt
        self.register_buffer("famw", torch.tensor(M, dtype=torch.float32))      # (n_fam, n_lines)

    def scores(self, x):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                       # (B, K, L) envelope per band
        e = e[..., : self.L]
        e = e - e.mean(-1, keepdim=True)                   # remove DC (mean rectified level)
        E = torch.fft.rfft(e * self.hann, dim=-1).abs()    # envelope spectrum, (B, K, nbin)
        med = E[..., self.lo_bin: self.hi_bin + 1].median(-1, keepdim=True).values
        R = E / (med + 1e-12)                              # line height in units of the background median
        Bn, K, _ = R.shape
        n_lines, S = self.idx.shape
        g = R[..., self.idx.reshape(-1)].reshape(Bn, K, n_lines, S).max(-1).values   # best bin in each window
        fam = torch.einsum("bkl,fl->bkf", g, self.famw)   # (B, K, n_fam) weighted mean per family and band
        return fam.max(dim=1).values                       # best resonance band per family, (B, n_fam)

    def forward(self, x):
        s = self.scores(x)
        s_ir, s_spin, s_cage, s_or = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        # rolling element: either signature suffices (spin lines are often weak for rollers, whose defect
        # contact is intermittent; the cage-rate line is then the clearest evidence)
        s_b = torch.maximum(s_spin, s_cage)
        # explaining away: BPFO = NB*FTF, so a train repeating once per cage revolution also puts energy at
        # BPFO. Only the cage evidence ABOVE the decision level TAU (i.e. beyond what noise can produce) is
        # subtracted, so OR sensitivity is unchanged whenever there is no real cage-rate line.
        s_or = s_or - torch.relu(s_cage - TAU)
        normal = torch.full_like(s_ir, TAU)                # Normal wins unless some family exceeds TAU
        return torch.stack([normal, s_ir, s_b, s_or], dim=1)
