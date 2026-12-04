"""Network iter2 for the railway axlebox bearing (48 kHz, 4 s windows of 192000 samples).

Changes with respect to the deployed v1 (see REASONING_iter1.md):
  1. Scale invariance. v1's LayerNorm has eps=1e-5 added to the VARIANCE of the envelope spectrum. v1 was written for a
     motor whose acceleration is ~0.1-1 g; this axlebox at a few hundred rpm gives ~0.01 g, the envelope-spectrum
     variance is ~1e-8 << eps, and every z-score is crushed towards 0 (the IR case got z~0.8 at BPFI).
     Now the z-score is computed explicitly with std + a RELATIVE floor, so it depends only on spectral shape.
  2. Whole-window envelope spectrum (4 s -> 0.25 Hz resolution) instead of eight 0.5 s chunks (2 Hz). At 200-500 rpm
     the shaft frequency is 3.3-8.3 Hz, so 2 Hz resolution cannot separate a fault line from its +-1x sidebands, nor
     BPFO (6.19x) from IR sidebands at (BPFI-3)x = 5.81x.  Envelope rate 3000 Hz (pool 16) so that 2nd harmonics of
     BPFI stay below Nyquist up to 2000 rpm for bearings with up to ~20 rolling elements.
  3. Frequency grid in ORDERS (multiples of shaft speed), so the same network is valid from 200 to 2000 rpm.
  4. Physically motivated templates: IR = BPFI, 2xBPFI and the +-1x sidebands (the inner-race defect rotates with the
     shaft through the load zone, so its impact train is amplitude-modulated at 1x). v1 gave 3xBPFI full weight, but
     the impulse response of the housing and the load-zone modulation spread the 3rd harmonic into sidebands; it is
     now a weaker term (weight 1/h). B and OR keep the v1 lines (2xBSF, BSF, 4xBSF; BPFO, 2xBPFO) with 1/h weights.
  5. (iter2) Shaft-harmonic guard: bins at integer orders (wheel flats, out-of-round wheels, imbalance repeat once per
     revolution) are removed from fault slots and from the background; see __init__.
All fault frequencies come from t2w_base.fault_orders(); nothing is fitted to data.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders

FS = 48000
N = 192000                        # 4 s window
BANDS = [(1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000), (16000, 22000)]   # v1 resonance bands
TAPS = 255
POOL = 16                         # envelope at 3000 Hz: Nyquist 1500 Hz > 2*BPFI for Z<=20 rollers at 2000 rpm
FENV = FS / POOL
TAU = 3.0                         # z-score threshold (v1's a-priori value: 3 sigma of the background spectrum)
TOL_REL = 0.015                   # +-1.5 % on fault frequencies: rolling-element slip (1-2 %) and speed-measurement error
REVS = 16                         # shaft revolutions per spectral segment (resolution argument in __init__)
CLASSES = ["Normal", "IR", "B", "OR"]


def bandpass(lo, hi, n=TAPS):
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())


def templates():
    """(class, [(order, weight)]). Weights 1/h for the h-th harmonic: the envelope of a train of decaying resonance
    bursts has harmonic amplitudes that fall with h (finite burst duration + load-zone modulation)."""
    o = fault_orders()
    bpfi, bsf, bpfo = o["bpfi"], o["bsf"], o["bpfo"]
    return {
        # IR: carrier BPFI, its 2nd harmonic, and the 1x modulation sidebands (defect rotates with the shaft).
        "IR": [(bpfi, 1.0), (2 * bpfi, 0.5), (3 * bpfi, 1 / 3), (bpfi - 1, 0.5), (bpfi + 1, 0.5)],
        # B: a roller defect hits both races -> 2xBSF dominates; BSF itself (one race) half; 4xBSF = 2nd harmonic of 2xBSF.
        "B": [(2 * bsf, 1.0), (bsf, 0.5), (4 * bsf, 0.5)],
        # OR: stationary defect in the load zone -> pure BPFO comb, no shaft modulation.
        "OR": [(bpfo, 1.0), (2 * bpfo, 0.5), (3 * bpfo, 1 / 3)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        self.fr = fr
        K = len(BANDS)
        self.K = K
        # 1) band-pass filter bank (same physics as v1: excite the structural resonances hit by the impacts)
        self.fb = nn.Conv1d(1, K, TAPS, bias=False, padding=TAPS // 2)
        w = np.stack([bandpass(lo, hi)[::-1] for lo, hi in BANDS])[:, None, :]
        # 2) rectification |y| + low-pass/decimation = envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        Lw = N // POOL
        # Averaged (Welch) envelope spectrum. Segment length = REVS shaft revolutions (at most the whole window):
        # Hann main-lobe half-width 2/T = fr*2/REVS = 0.125x, enough to separate BPFO from IR sidebands (>=0.3x apart
        # for any usual geometry), while averaging several segments lowers the variance of the noise floor (a single
        # periodogram bin is Rayleigh-distributed, so the max over a tolerance slot and over bands sits near TAU).
        L = min(Lw, int(round(REVS / fr * FENV)))
        self.L = L
        self.hop = L // 2                             # 50 % overlap (Hann windows: nearly independent segments)
        hann = np.hanning(L)
        self.register_buffer("hann", torch.tensor(hann / hann.sum(), dtype=torch.float32))
        df = FENV / L                                 # bin spacing of the segment spectrum
        freqs = np.arange(L // 2 + 1) * df
        tpl = templates()
        # SHAFT-HARMONIC GUARD (new in iter2). On a railway axle, wheel flats, out-of-round / polygonised wheels, rail
        # joints at fixed spacing and axle imbalance all repeat ONCE PER WHEEL REVOLUTION, so they put a comb of lines
        # at the INTEGER orders k*1x into the envelope spectrum (a short impact has a flat spectrum -> many k). No
        # bearing defect produces lines at integer orders except through the 1x modulation of the IR comb, whose lines
        # sit at h*BPFI+-k, i.e. offset from the integers by frac(h*BPFI). iter1's tolerance slot of BPFI (8.81x +-0.20x
        # for the FAG 22205) contained the 9x bin, and the slots of BPFI+-1 contained 8x and 10x, so a wheel flat was
        # read as an inner-race fault (checked: a once-per-rev impact train added to the healthy windows at 0.3x their
        # RMS gives IR on 5/5 in iter1). Fix: bins inside the Hann main lobe of an integer-order line (|d| < 2 bins, the
        # main-lobe half-width of a Hann window) are removed from every fault slot and from the background, so that
        # integer-order energy is neither fault evidence nor part of the bearing noise floor.
        # If removing them would empty the slot of a line (a fault frequency within ~1 bin of an integer order: such a
        # line is physically indistinguishable from a shaft harmonic at this resolution) the line keeps its full slot.
        dord = freqs / fr                              # bin centres in orders
        integ = np.abs(dord - np.round(dord)) < 2 * df / fr - 1e-9
        integ &= np.round(dord) >= 1
        # 3) background region for the z-score: from 0.5x (above the DC/rigid-body leakage) to just above the highest
        #    template line; expressed in orders so it scales with speed, capped below the envelope Nyquist.
        top = max(m for c in tpl.values() for m, _ in c) + 1.0
        fmax = min(top * fr, 0.9 * FENV / 2)
        bg = np.where((freqs >= 0.5 * fr) & (freqs <= fmax) & ~integ)[0]
        self.register_buffer("bg", torch.tensor(bg, dtype=torch.long))
        # 4) one slot per (class, line): the bins within +-(TOL_REL*f0 + 1 bin); max over the slot (MaxPool)
        # Lines of the OTHER fault mechanisms (orders), used to drop ambiguous template lines: a line whose tolerance
        # slot overlaps the slot of a line that another fault also produces cannot tell the two apart (e.g. for the
        # FAG 22205 4xBSF = 10.80x lies on the IR sideband BPFI+2 = 10.81x, and 3xBPFO = 18.56x on 2xBPFI+1 = 18.63x).
        o = fault_orders()
        comb = {
            "IR": [h * o["bpfi"] + k for h in (1, 2, 3) for k in (-2, -1, 0, 1, 2)],   # IR comb: shaft-modulated
            # B: BSF (one race) and the EVEN harmonics 2,4,6xBSF (a roller defect strikes both races per spin), plus
            # cage (FTF) sidebands of 2xBSF; odd harmonics 3,5xBSF are weak and are not treated as B evidence.
            "B": [h * o["bsf"] for h in (1, 2, 4, 6)] + [2 * o["bsf"] + k * o["ftf"] for k in (-1, 1)],
            "OR": [h * o["bpfo"] for h in range(1, 5)],
        }
        def tol_of(m):                                # slot half-width in orders (same rule as the slots below)
            return TOL_REL * m + df / fr
        slots, harm_w = [], []
        for c in ["IR", "B", "OR"]:
            hw = []
            for q, (mult, wt) in enumerate(tpl[c]):
                f0 = mult * fr
                if f0 > fmax or f0 < 0.5 * fr:       # line not observable at this speed: dropped, weights renormalised
                    continue
                foreign = [m for cc, ms in comb.items() if cc != c for m in ms]
                clash = any(abs(mult - m) < tol_of(mult) + tol_of(m) for m in foreign)
                if clash and q > 0:                   # never drop the primary line (first entry) of a class
                    continue
                tol = TOL_REL * f0 + df
                inslot = np.abs(freqs - f0) <= tol
                idx = np.where(inslot & ~integ)[0]
                if len(idx) == 0:                     # line within ~1 bin of an integer order: keep full slot
                    idx = np.where(inslot)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        G = np.zeros((len(slots), S), dtype=np.int64)
        for s, idx in enumerate(slots):
            G[s] = [idx[min(q, len(idx) - 1)] for q in range(S)]   # pad by repetition (max unaffected)
        self.register_buffer("G", torch.tensor(G))
        # Look-elsewhere correction: the max of n background bins (robust z ~ N(0,1)) is ~sqrt(2 ln n) even with no
        # fault. Subtracting it per slot makes each line's score an EXCESS over what noise alone produces in a slot of
        # that width, so TAU keeps v1's meaning (3 sigma) independently of slot width, speed and resolution.
        nb = np.array([len(i) for i in slots], dtype=float)
        expmax = np.sqrt(2 * np.log(np.maximum(nb, 1.0)))
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=True)
        hb = -(H * expmax[None, :]).sum(1)            # weighted mean of the per-slot noise expectation
        # 5) head: Normal = constant TAU, fault logit = its harmonic z-score (as in v1)
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w.copy(), dtype=torch.float32))
            self.harm.weight.copy_(torch.tensor(H, dtype=torch.float32))
            self.harm.bias.copy_(torch.tensor(hb, dtype=torch.float32))
            self.head.weight.copy_(torch.tensor(Wh, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        B = x.shape[0]
        x = x[:, :, :N]
        # scale invariance: divide by window RMS (fault diagnosis by spectral SHAPE, not by sensor gain or speed level)
        x = x - x.mean(-1, keepdim=True)
        x = x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-12)
        e = self.pool(self.fb(x).abs())                      # (B, K, L) envelope per band
        seg = e.unfold(-1, self.L, self.hop)                 # (B, K, M, L) overlapping segments
        seg = seg - seg.mean(-1, keepdim=True)               # remove DC of the envelope
        spec = torch.fft.rfft(seg * self.hann, dim=-1).abs().mean(2)   # averaged envelope spectrum (B, K, F)
        bgv = spec[..., self.bg]
        # ROBUST z-score: median and MAD of the background. A real fault puts a whole comb of lines (harmonics and
        # +-1x sidebands) into the background; with mean/std (v1's LayerNorm) those lines inflate the std and hide
        # themselves. 1.4826*MAD = std for Gaussian noise, so TAU keeps its meaning of "sigmas above the floor".
        # The floor 1e-3*median is RELATIVE, never an absolute eps (v1's LayerNorm eps crushed small signals).
        mu = bgv.median(-1, keepdim=True).values
        sd = 1.4826 * (bgv - mu).abs().median(-1, keepdim=True).values + 1e-3 * mu
        zs = (spec - mu) / sd
        g = zs[..., self.G].max(-1).values                   # (B, K, nslots): best bin in each tolerance slot
        sc = self.harm(g).max(dim=1).values                  # weighted lines per class, best band
        return sc

    def forward(self, x):
        return self.head(self.scores(x))
