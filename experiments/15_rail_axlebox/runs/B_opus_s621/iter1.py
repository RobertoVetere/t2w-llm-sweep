"""Network iter1 for the railway axlebox bearing (4 s windows, 48 kHz, 192000 samples).

Written from bearing physics; nothing is fitted. All fault frequencies come from t2w_base.fault_orders(), so the
network is moved to another bearing/axlebox by changing the geometry (NB, DBALL, DPITCH, ANG) and the speed only.

Pipeline (per window, no chunking any more):
  Conv1d band-pass bank (the v1 bands)  -> |.| (rectification)  -> AvgPool (low-pass + decimation: envelope)
  -> remove mean, Hann window, zero-padded rFFT over the whole 4 s (0.25 Hz resolution, 0.0625 Hz bins)
  -> divide each fault line by the LOCAL median of the envelope spectrum around it (robust noise floor; railway
     windows are full of non-periodic track impacts, so mean/std is pulled up by them while the median is not)
  -> per fault line: max over a slip-tolerance window -> evidence = ReLU(A - A0)
  -> per class: weighted mean of line evidence (Linear) -> max over bands
  -> cage-modulation gate: impacts whose envelope is modulated at the cage frequency FTF come from a part that
     travels with the cage (a rolling element), not from the fixed outer race
  -> logits [Normal, IR, B, OR], Normal = constant TAU.
"""
import math
import numpy as np
import torch
import torch.nn as nn

import t2w_base
from t2w_base import fault_orders

FS = 48000
N_WIN = 192000                 # 4 s deployed window
TAPS = t2w_base.TAPS           # same FIR length as v1
BANDS = t2w_base.BANDS         # same resonance bands as v1 (the useful band depends on the housing; take the max)
POOL = 16                      # envelope sampled at 48000/16 = 3000 Hz -> Nyquist 1500 Hz. Needed because at
                               # 2000 rpm (33 Hz) 3*BPFI of a ~20-element bearing reaches ~1200 Hz.
FENV = FS / POOL
ZPAD = 4                       # zero padding factor: bins of 1/(4 s * 4) = 0.0625 Hz so that the max over the
                               # tolerance window does not lose energy to scalloping between bins.
T_RES = N_WIN / FS             # 4 s -> true frequency resolution 1/T_RES = 0.25 Hz
SLIP = 0.015                   # rolling elements slip 1-2 % with respect to kinematics: the cage (and therefore
                               # BPFO, BSF, FTF) runs up to ~1.5 % slower than the formulas -> relative tolerance.
A0 = 3.0                       # line threshold in units of the local spectrum median. For Gaussian noise the envelope
                               # spectrum magnitude is Rayleigh: P(A > a*median) = exp(-ln2 * a^2); a = 3 gives
                               # 0.2 % per bin, so the part of a line above 3x median is evidence of periodicity.
TAU = 1.0                      # Normal logit. A class needs its lines on average 1 median above A0 (i.e. ~4x the
                               # median, per-bin noise probability exp(-ln2*16) = 1.5e-5) to beat Normal.
REFW = 0.3                     # local floor window +-30 % of the line: wide enough (>= 8 resolution cells) that the
                               # line and its sidebands are a minority of the bins, narrow enough to follow the slope.
C0 = 4.0                       # cage gate start: healthy axleboxes show some cage line from cage clearance rattle
                               # (up to ~4x median seen in healthy windows of this axlebox, i.e. just above noise A0=3);
C1 = 8.0                       # gate fully open at 2*C0: a cage line that strong is a dominant modulation.
CLASSES = ["Normal", "IR", "B", "OR"]


def lines():
    """Lines (multiple of shaft speed, weight) per family. Harmonic weights as in v1."""
    o = fault_orders()
    return {
        # inner race: BPFI, its 3rd harmonic, and 1x sidebands (defect rotates with the shaft through the load zone)
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # rolling element: the defect strikes both races once per roller spin -> even BSF harmonics (2BSF, 4BSF),
        # weaker BSF; and since the roller is carried by the cage through the load zone, sidebands at 2BSF +- FTF.
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5),
              (2 * o["bsf"] - o["ftf"], 0.5), (2 * o["bsf"] + o["ftf"], 0.5)],
        # outer race: fixed defect in the load zone, BPFO and harmonic, constant amplitude (no modulation)
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
        # cage modulation: FTF and 2FTF lines of the envelope
        "CAGE": [(o["ftf"], 1.0), (2 * o["ftf"], 1.0)],
    }


def bandpass(lo, hi, n=TAPS):
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) band-pass bank (unit energy FIRs, as v1)
        self.fb = nn.Conv1d(1, K, TAPS, bias=False)
        w = np.zeros((K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            w[k, 0] = bandpass(lo, hi)[::-1]
        # 2) envelope low-pass + decimation
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (N_WIN - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        NF = ZPAD * L
        self.NF = NF
        df = FENV / NF                                   # bin spacing (Hz)
        freqs = np.arange(NF // 2 + 1) * df
        fam = lines()
        # 3) line windows f0 +- (SLIP*f0 + 1 resolution cell 1/T_RES), and for each line a LOCAL noise-floor window
        #    f0 +- max(REFW*f0, 8 cells). The envelope spectrum of a railway axlebox has a sloping floor (random track
        #    impacts put most energy at low frequency), so a line must be compared with the floor around it, not with
        #    a global median: otherwise low lines (FTF) look strong and high lines (3*BPFI) look weak.
        names, idxs, wts, refs = [], [], [], []
        for c in ["IR", "B", "OR", "CAGE"]:
            for mult, wt in fam[c]:
                f0 = mult * fr
                tol = SLIP * f0 + 1.0 / T_RES
                idx = np.where(np.abs(freqs - f0) <= tol)[0]
                half = max(REFW * f0, 8.0 / T_RES)
                ref = np.where((np.abs(freqs - f0) <= half) & (freqs >= 2.0 / T_RES))[0]   # skip the 2 cells at DC
                if len(idx) == 0 or f0 + tol > 0.9 * FENV / 2:   # line above the envelope band: not observable
                    idx = np.array([1]); ref = np.array([1, 2]); wt = 0.0
                names.append(c); idxs.append(idx); wts.append(wt); refs.append(ref)
        R = max(len(r) for r in refs)
        # reference windows padded with -1 markers -> handled with NaN + nanmedian in forward
        Rm = np.full((len(refs), R), -1, dtype=np.int64)
        for s_, r in enumerate(refs):
            Rm[s_, :len(r)] = r
        self.register_buffer("ridx", torch.tensor(np.maximum(Rm, 0).reshape(-1), dtype=torch.long))
        self.register_buffer("rvalid", torch.tensor(Rm >= 0))
        self.R = R
        S = max(len(i) for i in idxs)
        G = np.zeros((len(idxs), S), dtype=np.int64)
        for s, idx in enumerate(idxs):
            G[s] = np.concatenate([idx, np.full(S - len(idx), idx[-1])])   # pad by repetition (max unaffected)
        self.register_buffer("gidx", torch.tensor(G.reshape(-1), dtype=torch.long))
        self.nl, self.S = len(idxs), S
        # 5) per-family weighted mean of line evidence (weights normalised to sum 1 within a family)
        fams = ["IR", "B", "OR", "CAGE"]
        H = np.zeros((4, len(idxs)))
        for j, (c, wt) in enumerate(zip(names, wts)):
            H[fams.index(c), j] = wt
        H = H / np.maximum(H.sum(1, keepdims=True), 1e-12)
        self.harm = nn.Linear(len(idxs), 4, bias=False)
        # cage line strength (not evidence): mean of raw A over the CAGE lines
        Hc = np.array([wt if c == "CAGE" else 0.0 for c, wt in zip(names, wts)])
        Hc = Hc / max(Hc.sum(), 1e-12)
        self.register_buffer("hcage", torch.tensor(Hc, dtype=torch.float32))
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.harm.weight.copy_(torch.tensor(H, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def envelope_spectrum(self, x):
        e = self.pool(torch.abs(self.fb(x)))             # (B, K, L) envelope in each band
        e = e - e.mean(-1, keepdim=True)
        e = e * self.hann
        return torch.fft.rfft(e, n=self.NF).abs()        # (B, K, NF/2+1)

    def forward(self, x, return_scores=False):           # x: (B, 1, 192000)
        Sp = self.envelope_spectrum(x)
        B, K, _ = Sp.shape
        peak = Sp.index_select(-1, self.gidx).view(B, K, self.nl, self.S).max(-1).values   # (B, K, lines)
        r = Sp.index_select(-1, self.ridx).view(B, K, self.nl, self.R)
        r = torch.where(self.rvalid, r, torch.full_like(r, float("nan")))
        floor = torch.nanmedian(r, dim=-1).values        # local robust noise floor of each line
        a = peak / (floor + 1e-12)                       # line strength in units of the local median
        ev = torch.relu(a - A0)                          # evidence above the noise level
        fam = self.harm(ev)                              # (B, K, 4): IR, B, OR, CAGE evidence per band
        fam = fam.max(dim=1).values                      # best band (the resonance that carries the impacts)
        cage = (a * self.hcage).sum(-1).max(dim=1).values   # raw cage-line strength, best band
        # cage gate: 0 below C0 (healthy cage rattle), 1 above C1 (dominant FTF modulation)
        g = torch.clamp((cage - C0) / (C1 - C0), 0.0, 1.0)
        ir, bb, orr = fam[:, 0], fam[:, 1], fam[:, 2]
        # A BPFO-rate impact train (BPFO = NB*FTF, i.e. the cage-locked roller pass rate) that is modulated at FTF is
        # tied to something travelling with the cage: a damaged roller (whose debris/edge marks the races as it is
        # carried round) rather than a fixed outer-race spall, which is struck with constant amplitude in the load
        # zone and shows no FTF modulation. So with the gate open that evidence moves from OR to B.
        b_score = bb + g * orr
        or_score = (1.0 - g) * orr
        normal = torch.full_like(ir, TAU)
        out = torch.stack([normal, ir, b_score, or_score], dim=1)
        if return_scores:
            return out, dict(fam=fam, cage=cage, gate=g)
        return out
