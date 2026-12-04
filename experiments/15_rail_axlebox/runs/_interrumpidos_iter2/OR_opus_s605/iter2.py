"""Bearing network iter2 for railway axleboxes (Normal, IR, B, OR), written from physics, no fitting.

iter2 change (see REASONING_iter2.md): SPEED-SCALE SCAN. iter1 looked for each fault line only within +-1 % of the
nominal f0 = order * rpm/60, so a 2 % error between the `rpm` given and the true axle speed made the confirmed OR fault
of case 0 (24x background) vanish completely. On a railway vehicle the axle speed is very often derived from train
speed and a nominal wheel diameter, which wears from ~920 to ~840 mm (-9 %), and rolling elements of a loaded bearing
slip 1-2 %. iter2 evaluates the whole template set at a ladder of speed scales s in [1-SPEED_ERR, 1+SPEED_ERR]; at
each s ALL lines of a class (and the masked shaft harmonics) move together, because a speed error scales every
frequency by the same factor, and the class score is the best s. Requiring the harmonic family to stay coherent at
a single s keeps the false-alarm rate low, unlike simply widening every slot.

Unchanged from iter1:

Changes with respect to the deployed v1 (`t2w_base.Net`), see REASONING_iter1.md:
  1. The envelope spectrum is computed coherently over the WHOLE 4 s window instead of eight 0.5 s chunks whose
     logits are averaged. Resolution goes from 2 Hz to 0.25 Hz and the coherent SNR of a periodic fault line grows
     ~sqrt(8). At axle speeds of a few hundred rpm a 0.5 s chunk holds only ~4 revolutions and cannot separate a
     fault line from the neighbouring integer shaft harmonic (e.g. BPFO = 6.185x is 1.5 Hz from 6x at 500 rpm).
  2. Background normalisation: amplitude divided by the MEDIAN of the envelope spectrum (robust) instead of the
     z-score of LayerNorm (mean/std are inflated by the fault's own harmonics and by the large non-periodic wheel/
     rail impacts present on railway vehicles).
  3. Bins that sit on an integer multiple of shaft speed are masked out of the fault slots (wheel out-of-round,
     wheel flats and axle unbalance produce strong 1x harmonics in a railway axlebox; they are not bearing faults).
  4. OR template gets its 3rd harmonic (stationary outer-race defect in the load zone: impacts are not amplitude
     modulated, so the envelope spectrum is a long series of BPFO harmonics).
  5. Envelope sampled at 3000 Hz (pool 16) instead of 1500 Hz so 3xBPFI and its sidebands stay below Nyquist up to
     2000 rpm; extra overlapping bands so a resonance between two v1 bands is not lost.
IR and B templates are those of v1 (same harmonics and weights), only the measurement around them changed.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders, bandpass, TAPS

FS = 48000
WIN = 192000                     # 4 s deployed window, analysed as one coherent block
POOL = 16                        # envelope rate 48000/16 = 3000 Hz -> Nyquist 1500 Hz > 3*BPFI*fr (+1x) at 2000 rpm
FENV = FS / POOL
# Overlapping bands (each ~1 octave or less) spanning the structural resonances of an axlebox housing. A fault excites
# a resonance whose position depends on the housing, so we take the best band (max) as v1 did; the overlap ensures a
# resonance straddling a v1 band edge still falls fully inside one band.
BANDS = [(1000, 3000), (2000, 4000), (3000, 6000), (4000, 8000), (6000, 10000),
         (8000, 12000), (10000, 16000), (16000, 22000)]
# Threshold on the harmonic-averaged peak/median ratio. For noise only, envelope-spectrum magnitudes are ~Rayleigh,
# for which P(A > t*median) = exp(-ln2 * t^2). t = 4 gives 1.5e-5 per bin; with ~8 bands x ~10 slots x ~6 bins
# searched (~500 tests) the false-alarm rate on one harmonic is < 1 %, and requiring the WEIGHTED MEAN of the
# harmonics to exceed it makes it far smaller. Same role as TAU = 3 (z-score) in v1.
TAU = 4.0
SPEED_TOL = 0.01                 # 1 % of f0 per slot: rolling-element/cage slip (~1 %) at a given speed scale
# Speed-scale scan half-width: if rpm comes from train speed with a mid-life wheel diameter (~880 mm for wheels
# worn 920 -> 840 mm) the error is up to +-4.5 %; 5 % covers it. Kept well below the smallest relative gap between
# fault orders of different classes (e.g. 2*BSF=5.40 vs BPFO=6.19 here: 14 %; 6205: 4.71 vs 5.42: 15 %), so a
# scaled line of one class cannot land on the nominal line of another.
SPEED_ERR = 0.05
# Scale step = SPEED_TOL: each slot already covers +-SPEED_TOL around s*f0, so adjacent scales overlap and every
# speed in the scan range is covered with no gap (2*SPEED_ERR/SPEED_TOL + 1 = 11 scales).
SCALE_STEP = SPEED_TOL
LOBE_BINS = 2                    # Hann main lobe is +-2 bins: tolerance floor and half-width of shaft-harmonic mask


def templates():
    """(class, [(multiple of shaft speed, weight)]). IR and B as in v1; OR gets 3*BPFO (weight 0.5, decaying)."""
    o = fault_orders()
    return {
        # inner race rotates through the load zone -> BPFI and its 1x sidebands (amplitude modulation)
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        # a rolling-element defect hits both races once per spin -> 2*BSF dominant, BSF weaker
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # stationary outer-race defect in the load zone -> unmodulated harmonic series of BPFO
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        K = len(BANDS)
        self.K = K
        # 1) band-pass bank as +h/-h pairs; ReLU then pair sum = |y| (rectification), as in v1
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0], w[2 * k + 1, 0] = h, -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 2) low-pass + decimate -> envelope at 3000 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        df = FENV / L                                        # bin spacing, ~0.25 Hz
        freqs = np.arange(L // 2 + 1) * df
        tpl = templates()
        max_order = max(m for c in tpl.values() for m, _ in c)
        # 3) background range for the median: 0.5x shaft (above the DC leakage of the Hann window) up to 1.2x the
        #    highest template order (covers every line we look at), capped at 0.9 of the envelope Nyquist.
        f_lo = max(0.5 * fr, 3 * df)
        f_hi = min(1.2 * max_order * fr, 0.9 * FENV / 2)
        bg = np.where((freqs >= f_lo) & (freqs <= f_hi))[0]
        self.register_buffer("bg", torch.tensor(bg, dtype=torch.long))
        # 4) slot selection on the full spectrum, for every speed scale s of the scan
        nbin = len(freqs)
        nsc = int(round(SPEED_ERR / SCALE_STEP))
        scales = 1.0 + SCALE_STEP * np.arange(-nsc, nsc + 1)
        self.nscale = len(scales)
        all_slots, all_w = [], []
        for sc_ in scales:
            frs = fr * sc_                                  # hypothesised true shaft speed
            shaft_h = np.arange(1, int(freqs[-1] / frs) + 2) * frs
            near_shaft = np.min(np.abs(freqs[:, None] - shaft_h[None, :]), axis=1) <= LOBE_BINS * df
            slots, harm_w = [], []
            for c in ["IR", "B", "OR"]:
                hw = []
                for mult, wt in tpl[c]:
                    f0 = mult * frs
                    tol = max(SPEED_TOL * f0, LOBE_BINS * df)
                    idx = np.where(np.abs(freqs - f0) <= tol)[0]
                    keep = idx[~near_shaft[idx]]
                    # a line lying on an integer shaft harmonic cannot be told apart from wheel/axle effects; if
                    # the geometry puts it there we drop the slot (weight 0) rather than read a shaft line as a fault
                    if len(keep) == 0 or f0 > f_hi:
                        keep, wt = idx[:1] if len(idx) else np.array([0]), 0.0
                    slots.append(keep)
                    hw.append(wt)
                hw = np.array(hw, dtype=float)
                harm_w.append(hw / hw.sum() if hw.sum() > 0 else hw)
            all_slots.append(slots)
            all_w.append(harm_w)
        nh = len(all_slots[0])
        S = max(len(sl) for slots in all_slots for sl in slots)
        self.S, self.nh = S, nh
        # one-hot bin selection stored as indices (same as a one-hot Linear layer, without a dense 6000-wide matrix)
        I = np.zeros((self.nscale, nh, S), dtype=np.int64)
        for a_, slots in enumerate(all_slots):
            for b_, idx in enumerate(slots):
                I[a_, b_] = idx[np.minimum(np.arange(S), len(idx) - 1)]   # pad by repetition (max unaffected)
        self.register_buffer("gidx", torch.tensor(I.reshape(-1), dtype=torch.long))
        # per-scale harmonic weights: (nscale, 3, nh) weighted mean of harmonic ratios of each class
        H = np.zeros((self.nscale, 3, nh))
        for a_, harm_w in enumerate(all_w):
            s0 = 0
            for c, hw in enumerate(harm_w):
                H[a_, c, s0:s0 + len(hw)] = hw
                s0 += len(hw)
        self.register_buffer("H", torch.tensor(H, dtype=torch.float32))
        # 5) logits: Normal = TAU constant, fault class = its harmonic-averaged peak/median ratio
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, 192000)
        x = x[:, :, :WIN]
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L) envelope
        e = e - e.mean(dim=-1, keepdim=True)            # remove DC (mean rectified level)
        A = torch.fft.rfft(e * self.hann, dim=-1).abs()  # envelope spectrum (fixed linear map + modulus)
        med = A.index_select(-1, self.bg).median(dim=-1, keepdim=True).values
        r = A / (med + 1e-12)                           # peak / background ratio
        B_, K, _ = r.shape
        g = r.index_select(-1, self.gidx).view(B_, K, self.nscale, self.nh, self.S)
        g = g.max(dim=-1).values                        # best bin inside each slot (slip tolerance)
        sc = torch.einsum("bksh,sch->bksc", g, self.H)  # class score per band and speed scale
        sc = sc.amax(dim=(1, 2))                        # best band, best speed scale (coherent family)
        out = self.head(sc)
        return (out, sc) if return_scores else out
