"""iter1: hand-written bearing-fault network (Text-to-Weights), successor of v1.

Same signal chain as v1 (t2w_base.HandNet): band-pass bank -> |.| -> low-pass ->
envelope spectrum by phase-max Fourier -> per-band z-score (LayerNorm). What
changes is the template stage:
  * v1 only had a Ball template; IR and OR logits were hard-wired to 0, so no
    inner- or outer-race fault could ever be reported. iter1 adds IR and OR
    templates built from the bearing kinematics.
  * IR template = BPFI + shaft-rate sideband (BPFI +/- 1x) + 2xBPFI. Physics: an
    inner-race defect rotates with the shaft, so it passes through the load zone
    once per revolution; its impact train at BPFI is amplitude-modulated at 1x,
    which puts sidebands at BPFI +/- k*fr in the envelope spectrum.
  * OR template = BPFO + 2xBPFO. A stationary outer-race defect is not modulated
    by the shaft, so its signature is a harmonic series of BPFO. 3xBPFO is left
    out because 3*BPFO and 2*BPFI fall within one bin tolerance of each other
    for this geometry (3*3.585 = 10.755 vs 2*5.415 = 10.83), which would make an
    IR fault vote for OR.
  * IR and OR evidence is combined with Stouffer's rule, sum(z)/sqrt(n): each
    slot is a z-score of an envelope-spectrum bin, which for a healthy bearing is
    approximately zero-mean unit-variance noise; the sum of n such independent
    scores divided by sqrt(n) is again unit-variance, so the same a-priori
    threshold TAU keeps the same false-alarm meaning while independent
    confirmations (fundamental + sideband + harmonic) add up.
  * Bins of IR/OR slots are assigned to the nearest physical line (Voronoi rule)
    among all fault lines and the integer shaft harmonics k*fr. Integer shaft
    harmonics come from unbalance, misalignment, couplings or meshing, not from
    the bearing, and healthy machines show them (e.g. strong 4x and 8x); a bin
    closer to such a line than to the fault line is not evidence of a fault.
  * The Ball template and the Normal logit (constant TAU) are copied unchanged
    from v1, so v1's behaviour on B and its false-alarm level are preserved.
All fault frequencies come from t2w_base.fault_orders().
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      bandpass, fault_orders)


def tol_hz(f0):
    # Same bin tolerance as v1: 1 % of the line (speed uncertainty / slip of the
    # rolling elements, typically 1-2 %) plus 1 Hz (one grid step = the
    # resolution of a 0.5 s envelope window is 2 Hz, so +/-1 Hz is half of it).
    return 0.01 * f0 + 1.0


def class_lines():
    """Lines (in shaft orders) per class: list of slots, each slot = list of
    orders whose bins are pooled with a max, plus the slot weight and the
    combination rule of the class."""
    o = fault_orders()
    return {
        # v1 Ball template, unchanged (weighted mean, weights 1, 1, 0.5).
        "B": dict(rule="mean",
                  slots=[([2 * o["bsf"]], 1.0), ([4 * o["bsf"]], 1.0), ([o["bsf"]], 0.5)]),
        # IR: fundamental, the stronger of the two 1x sidebands (load-zone
        # modulation can favour either side), second harmonic. Equal weights:
        # no a-priori reason to trust one confirmation more than another.
        "IR": dict(rule="stouffer",
                   slots=[([o["bpfi"]], 1.0),
                          ([o["bpfi"] - 1.0, o["bpfi"] + 1.0], 1.0),
                          ([2 * o["bpfi"]], 1.0)]),
        # OR: fundamental and second harmonic of a stationary defect.
        "OR": dict(rule="stouffer",
                   slots=[([o["bpfo"]], 1.0), ([2 * o["bpfo"]], 1.0)]),
    }


def competing_lines(fr):
    """All physical lines (Hz) that a bin could belong to: every fault line of
    every class, and integer shaft harmonics up to the top of the grid."""
    o = fault_orders()
    fault = [o["bpfo"], 2 * o["bpfo"], 3 * o["bpfo"],
             o["bpfi"], 2 * o["bpfi"], 3 * o["bpfi"], o["bpfi"] - 1, o["bpfi"] + 1,
             o["bsf"], 2 * o["bsf"], 4 * o["bsf"], o["ftf"]]
    nmax = int(FGRID[-1] / fr) + 1
    shaft = [float(k) for k in range(1, nmax + 1)]
    return [m * fr for m in fault + shaft]


def slot_bins(orders, fr, prune):
    idx = set()
    lines = competing_lines(fr)
    for m in orders:
        f0 = m * fr
        cand = np.where(np.abs(FGRID - f0) <= tol_hz(f0))[0]
        for b in cand:
            if prune:
                # Voronoi rule: keep the bin only if its own line is (one of)
                # the nearest physical line(s) to it.
                d_own = abs(FGRID[b] - f0)
                d_other = min(abs(FGRID[b] - L) for L in lines if abs(L - f0) > 1e-9)
                if d_other < d_own:
                    continue
            idx.add(int(b))
    return sorted(idx)


class Net(nn.Module):
    CLASSES = ["Normal", "IR", "B", "OR"]

    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank (identical to v1): channel 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) ReLU(+h) + ReLU(-h) = |y|  (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation to the envelope rate FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (v1)
        tt = np.arange(L) / FENV
        hann = np.hanning(L)
        F = len(FGRID)
        P = np.zeros((F * NPH, L))
        for i, f in enumerate(FGRID):
            for j in range(NPH):
                v = hann * np.cos(2 * np.pi * f * tt - 2 * np.pi * j / NPH)
                P[i * NPH + j] = v - v.mean() * hann / hann.mean()
        P /= hann.sum()
        self.fourier = nn.Linear(L, F * NPH, bias=False)
        self.F = F
        self.norm = nn.LayerNorm(F, elementwise_affine=False)

        # 5) slots: one-hot bin selectors, max-pooled inside each slot
        spec = class_lines()
        order = ["IR", "B", "OR"]            # score index c -> logit c+1
        slots, owner, wts = [], [], []
        for c, name in enumerate(order):
            cl = spec[name]
            # B keeps v1's exact bins (no pruning) to preserve its behaviour.
            prune = name != "B"
            for orders, wt in cl["slots"]:
                idx = slot_bins(orders, fr, prune)
                if len(idx) == 0:
                    # the line is indistinguishable from another physical line
                    # at this speed: it carries no evidence, drop it.
                    continue
                slots.append(idx); owner.append(c); wts.append(wt)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) combine slots per class
        H = np.zeros((3, len(slots)))
        for c, name in enumerate(order):
            ids = [s for s in range(len(slots)) if owner[s] == c]
            if not ids:
                continue
            ww = np.array([wts[s] for s in ids])
            if spec[name]["rule"] == "mean":
                ww = ww / ww.sum()                      # v1: weighted mean
            else:
                ww = ww / math.sqrt((ww ** 2).sum())    # Stouffer: sum w z / sqrt(sum w^2)
            H[c, ids] = ww
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 7) logits: Normal = constant TAU (a-priori 3-sigma decision level);
        #    fault logit c = its score, so a fault wins only above TAU.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
