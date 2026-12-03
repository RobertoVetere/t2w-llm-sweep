"""iter1: hand-written bearing network for a railway axlebox, rewritten for low axle speeds.

Same physical principle as v1 (envelope analysis: band-pass -> rectify -> low-pass -> spectrum -> look at the
bearing fault frequencies), with these changes (see REASONING_iter1.md):

  1. The whole 4 s window is analysed at once (0.25 Hz resolution) instead of eight 0.5 s chunks (2 Hz resolution).
     At a few hundred rpm the cage line (FTF ~ 0.41x) and the rolling-element lines are only a few Hz apart from
     their neighbours; v1's 0.5 s chunk and its grid starting at 5 Hz could not see them at all.
  2. Spectrum grid in Hz derived from the axle speed and fault orders, envelope rate 3000 Hz so that 3xBPFI is
     below the envelope Nyquist up to ~2000 rpm.
  3. Detector = peak-to-median ratio of the envelope spectrum (a CFAR detector, threshold from Rayleigh statistics)
     instead of a mean/std z-score, which is dominated by the strong deterministic shaft lines on a railway axle.
  4. Cage (FTF) modulation is used to separate rolling-element from outer-race faults: an outer-race defect is fixed
     in the load zone and gives impacts of constant amplitude (no FTF line in the envelope); a damaged roller travels
     with the cage and enters/leaves the load zone once per cage revolution, so its impacts are amplitude-modulated at
     FTF.  A periodic pattern at the cage rate has harmonics k*FTF, and NB*FTF == BPFO exactly, so a roller defect
     can show a "BPFO" series; when it is accompanied by a cage line in an impact (resonance) band it is attributed
     to the rolling elements.
All fault frequencies come from t2w_base.fault_orders(); every constant is justified next to it.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders

FS = 48000                      # sampling rate of the axlebox accelerometer (Hz)
WIN = 192000                    # 4 s window
TAPS = 255                      # FIR length: transition width ~ 4*FS/TAPS ~ 750 Hz, small vs. the kHz-wide bands
POOL = 16                       # envelope rate FS/16 = 3000 Hz -> Nyquist 1500 Hz > 3*BPFI*fr at 2000 rpm (~880 Hz)
FENV = FS / POOL
NFFT = int(round(4.0 * FENV))   # 4 s of envelope -> bin spacing exactly 0.25 Hz (= 1 / window length)
DF = FENV / NFFT
# Analysis bands: structural resonances excited by impacts on an axlebox lie in the kHz range (same as v1).
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]
# Below ~2 kHz the axlebox response is dominated by wheel-rail and suspension excitation that is directly modulated by
# low-order rotations (wheel out-of-round at 1x, cage unbalance at FTF) in a healthy bearing too; only impacts excite
# the higher resonances. A cage line is therefore accepted as evidence of a travelling defect only in bands above this.
CAGE_MIN_HZ = 2000
# Detection threshold on the peak/median ratio. Envelope-spectrum magnitude of broadband noise is Rayleigh distributed;
# for Rayleigh, P(A > k*median) = exp(-(k*1.1774)^2 / 2): k=3 -> 2e-3, k=4 -> 1.5e-5 per bin. With ~5 bins per line,
# ~10 lines and 5 bands, k=4 keeps the false-alarm rate per window below ~1e-2 for noise. Normal logit = TAU.
TAU = 4.0
# Soft gate for the cage line: below 3x median it is indistinguishable from noise (P~2e-3 per bin), above 5x median
# (P~1e-9) it is certainly a deterministic component. Linear ramp between the two.
CAGE_LO, CAGE_HI = 3.0, 5.0
# Frequency tolerance: rolling-element frequencies deviate by up to ~1% from kinematics because of slip and
# contact-angle change under load; plus one bin (0.25 Hz) for the peak falling between bins.
SLIP = 0.01
CLASSES = ["Normal", "IR", "B", "OR"]


def bandpass(lo, hi, n=TAPS):
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())   # unit energy: equal noise gain per band


def templates():
    """Lines (order of shaft speed, weight) for each class. Weights: 1 for the primary lines a defect of that kind
    produces, 0.5 for secondary lines (higher harmonics / modulation sidebands), as in v1."""
    o = fault_orders()
    return {
        # inner-race defect rotates with the shaft: BPFI and its 1x sidebands (load-zone modulation once per rev)
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 0.5), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # roller defect hits both races once per roller revolution: 2xBSF is the main line, BSF (asymmetry between
        # the two contacts) and the cage sidebands 2BSF +- FTF (defect carried through the load zone by the cage)
        "B": [(2 * o["bsf"], 1.0), (o["bsf"], 0.5), (2 * o["bsf"] - o["ftf"], 0.5), (2 * o["bsf"] + o["ftf"], 0.5)],
        # outer-race defect: BPFO and harmonics, constant amplitude (fixed in the load zone)
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 0.5)],
        # cage line: evidence that impacts are modulated by the cage rotation
        "CAGE": [(o["ftf"], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) filter bank with +h/-h pairs -> ReLU -> pair sum = |band-passed signal| (full-wave rectification)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 2) low-pass + decimation to the envelope rate
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # Hann window against leakage of the strong shaft lines into neighbouring fault lines
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        freqs = np.arange(NFFT // 2 + 1) * DF
        tpl = templates()
        # 3) background = median of the envelope spectrum between 0.2x (above the DC/speed-fluctuation region) and
        #    one order above the highest line used (the region where the fault lines live).
        hi_order = max(m for c in tpl for m, _ in tpl[c]) + 1.0
        bg = np.where((freqs >= 0.2 * fr) & (freqs <= min(hi_order * fr, FENV / 2 * 0.95)))[0]
        self.register_buffer("bg_idx", torch.tensor(bg, dtype=torch.long))
        # 4) line selection: for each line, all bins within the tolerance; max over them (padded by repetition)
        lines, weights, owner = [], [], []
        names = ["IR", "B", "OR", "CAGE"]
        for ci, c in enumerate(names):
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = SLIP * f0 + DF
                idx = np.where(np.abs(freqs - f0) <= tol)[0]
                if len(idx) == 0 or f0 >= FENV / 2 * 0.95:
                    idx = np.array([0])   # line above the envelope Nyquist: point at DC bin (zeroed below)
                    wt = 0.0
                lines.append(idx); weights.append(wt); owner.append(ci)
        S = max(len(i) for i in lines)
        G = np.zeros((len(lines), S), dtype=np.int64)
        for s, idx in enumerate(lines):
            G[s] = idx[np.minimum(np.arange(S), len(idx) - 1)]
        self.register_buffer("line_idx", torch.tensor(G))
        # 5) harmonic combination: weighted mean of line ratios per class (weights normalised per class)
        H = np.zeros((len(names), len(lines)))
        for s, (c, wt) in enumerate(zip(owner, weights)):
            H[c, s] = wt
        H /= np.maximum(H.sum(1, keepdims=True), 1e-12)
        self.harm = nn.Linear(len(lines), len(names), bias=False)
        # cage evidence only from bands above CAGE_MIN_HZ (see comment at the constant)
        self.register_buffer("cage_band", torch.tensor([1.0 if lo >= CAGE_MIN_HZ else 0.0 for lo, _ in BANDS]))
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
            self.harm.weight.copy_(torch.tensor(H, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        x = x[:, :, :WIN]
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                        # (B, K, L) envelope per band
        e = e - e.mean(-1, keepdim=True)                    # remove DC (mean impact energy)
        E = torch.fft.rfft(e * self.hann, n=NFFT).abs()     # (B, K, NFFT/2+1), 0.25 Hz bins
        E[..., 0] = 0.0
        med = E[..., self.bg_idx].median(-1, keepdim=True).values.clamp_min(1e-12)
        R = E / med                                         # peak/median ratio (CFAR)
        Bn, K, _ = R.shape
        lines = R[..., self.line_idx].max(-1).values        # (B, K, n_lines)
        sc = self.harm(lines)                               # (B, K, 4): IR, B, OR, CAGE per band
        fam = sc[..., :3].max(1).values                     # best band per family (as v1)
        cage = (sc[..., 3] * self.cage_band).max(1).values  # best impact band for the cage line
        return fam, cage

    def forward(self, x):
        fam, cage = self.scores(x)
        ir, b, orr = fam[:, 0], fam[:, 1], fam[:, 2]
        # g = 1 when a cage line is certainly present in an impact band, 0 when it is at noise level.
        g = ((cage - CAGE_LO) / (CAGE_HI - CAGE_LO)).clamp(0.0, 1.0)
        # Outer-race defect gives no cage modulation: the BPFO series is attributed to OR with weight (1-g) and to the
        # rolling-element set (cage-periodic pattern, NB*FTF = BPFO) with weight g.
        logit_or = orr * (1.0 - g)
        logit_b = torch.maximum(b, orr * g)
        logit_n = torch.full_like(ir, TAU)
        return torch.stack([logit_n, ir, logit_b, logit_or], dim=1)
