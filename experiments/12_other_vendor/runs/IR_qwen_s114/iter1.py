"""Iter1: v1 (t2w_base.HandNet) + a physically written inner-race (IR) detector.

What changed vs v1
------------------
1. The IR template is written back from envelope-spectrum physics.  An inner-race
   defect is struck by each ball at the inner-race pass frequency BPFI, and --
   unlike an outer-race defect -- it rotates with the shaft, so its envelope
   spectrum carries the shaft-order lines 1x/2x as well; the severity of the
   impacts repeats at the ball-spin frequency BSF (the rolling-contact pattern
   on the defect).  The IR score is the band-max of the weighted sum of the
   per-band z-scores of these four components, read through the same
   tolerance-window gather as v1.
2. The bin gather now tolerates a template component falling outside the
   5-600 Hz envelope grid at a given speed (its slots stay zero and the class
   weights are renormalised over the audible components) instead of assuming
   every template frequency is on the grid.
3. The front end (filter bank -> |.| -> pooling -> Fourier module -> per-band
   z-score), the B and OR templates, and the a-priori decision threshold TAU
   are unchanged from v1, so B/OR/Normal behaviour is preserved by construction.

No weights are fitted to data: every number is a formula of the bearing
geometry (via t2w_base.fault_orders) or of the shaft speed, or the a-priori
threshold TAU inherited from v1.
"""
import math
import numpy as np
import torch, torch.nn as nn

from t2w_base import (FS, WIN, TAPS, POOL, BANDS, FGRID, NPH, TAU, CLASSES,
                      fault_orders, bandpass)

FENV = FS / POOL                       # envelope rate = 48000/32 = 1500 Hz


def templates():
    """class -> [(multiple of shaft speed, weight)] for the envelope spectrum.

    IR: BPFI (defect passage, 1.0)
        + 1x shaft (0.5) and 2x shaft (0.5): the defect is fixed to the inner
          race and therefore rotates at shaft speed, so the envelope carries
          the 1x/2x shaft lines; a stationary outer-race defect does not,
          which is exactly what discriminates IR from OR.
        + BSF (0.5): ball-spin modulation of the impact severity.
        Higher shaft harmonics are deliberately excluded: healthy machines can
        show strong high shaft harmonics in the envelope (e.g. 4x can reach
        z > 3), so the score relies on the combination with the BPFI line.
    B:  2xBSF, 4xBSF (1.0 each) + BSF (0.5) -- ball impacts at the spin
        frequency and its harmonics.  Unchanged from v1.
    OR: BPFO, 2xBPFO (1.0 each) -- balls pass a stationary defect at the
        outer-race pass frequency.  Unchanged from v1.
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (1.0, 0.5), (2.0, 0.5), (o["bsf"], 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0                # shaft frequency (Hz)
        self.K = K
        # 1) bank of bandpass filters: channel 2k = +h_k, 2k+1 = -h_k (v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]            # conv1d of torch is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) sum of pairs -> |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation: envelope at 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier module in NPH phases with Hann window, per-band z-score (v1)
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
        # 5) bin selection: for each (class, component) a tolerance window of
        #    1% of f0 + 1 Hz (one envelope bin ~ 2 Hz, Hann main lobe ~ 4 Hz),
        #    so the window always contains the whole main lobe of a tone at f0.
        CLS = ["IR", "B", "OR"]
        tpl = templates()
        slots, harm_w = [], []
        for c in CLS:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                # component inaudible at this speed (off the 5-600 Hz grid):
                # weight 0, it is excluded from the normalisation below
                hw.append(wt if len(idx) > 0 else 0.0)
            # renormalise over the audible components: score stays the
            # weighted average of what the sensor can actually see
            tot = sum(hw)
            hw = [x / tot if tot > 0 else 0.0 for x in hw]
            harm_w.append(np.array(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((self.nh * S, F))
        for s, idx in enumerate(slots):
            if len(idx) == 0:
                continue                       # inaudible: slot stays zero
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # fill by repeat
        self.gather = nn.Linear(F, self.nh * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, self.nh))
        s = 0
        for c in range(3):
            H[c, s:s + len(harm_w[c])] = harm_w[c]
            s += len(harm_w[c])
        self.harm = nn.Linear(self.nh, 3, bias=False)
        # 6) logits [Normal, IR, B, OR]:
        #    Normal = TAU, the a-priori 3-sigma threshold inherited from v1
        #    (healthy envelope lines at the fault frequencies stay well below
        #    it); each fault logit = its own spectral score, so a fault wins
        #    iff its combined score exceeds 3 z-units.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P),
                         (self.gather, G), (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L) envelope
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3): IR, B, OR
        sc = sc.max(dim=1).values                       # best band (MaxPool over K)
        out = self.head(sc)
        return (out, sc) if return_scores else out


def n_params(net):
    return sum(p.numel() for p in net.parameters())
