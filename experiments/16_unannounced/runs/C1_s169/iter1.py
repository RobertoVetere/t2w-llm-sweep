"""iter1: hand-written bearing diagnosis network (Text-to-Weights), successor of v1.

Same front end as v1 (band-pass bank -> rectification -> envelope at 1500 Hz ->
Fourier modulus -> per-band z-score of the envelope spectrum). What changes:

* v1 only had a ball (B) template; its IR and OR logits were the constant 0, so
  an inner-race fault could never be reported. iter1 adds an IR template and an
  OR template, built from the same bearing kinematics (fault_orders()).
* A template "slot" may now contain several frequencies (a line plus its
  sidebands); the slot value is the max z-score over all of them.
* The B template, the Normal threshold TAU and the head are unchanged, so v1's
  behaviour on ball faults and on healthy windows is preserved.

All weights come from formulas or from the physical arguments in the comments.
No parameter was fitted to data.
"""
import numpy as np
import torch, torch.nn as nn

from t2w_base import (FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU,
                      bandpass, fault_orders)

CLASSES = ["Normal", "IR", "B", "OR"]


def templates():
    """class -> list of (list of shaft orders merged into one slot, weight).

    A slot is a group of frequencies of which only the strongest counts
    (max), used to merge a line with its modulation sidebands. Orders are
    multiples of the shaft frequency; everything comes from fault_orders().
    """
    o = fault_orders()
    bpfi, bpfo, bsf = o["bpfi"], o["bpfo"], o["bsf"]
    return {
        # IR: the defect rotates with the shaft, so it passes through the load
        # zone once per revolution. The impact train at BPFI is therefore
        # amplitude-modulated at 1x shaft speed: energy of each BPFI harmonic
        # is split between n*BPFI and n*BPFI +/- 1x (merged into one slot),
        # and the envelope itself carries a 1x shaft line.
        # Weights: fundamental 1.0 (the most reliable line of an IR defect);
        # 2xBPFI 0.5 (harmonics decay and fall in the 1/f-weak part of the
        # envelope spectrum, so only half confidence); 1x shaft 0.5 (load-zone
        # modulation is specific to a rotating defect, but 1x can also come
        # from other rotating sources, so it is only supporting evidence and
        # alone can never reach TAU: max contribution is 0.5/2.0 of its z).
        "IR": [([bpfi, bpfi - 1.0, bpfi + 1.0], 1.0),
               ([2 * bpfi, 2 * bpfi - 1.0, 2 * bpfi + 1.0], 0.5),
               ([1.0], 0.5)],
        # B: unchanged from v1 (2xBSF, 4xBSF dominant since a ball hits both
        # races per spin; BSF itself half weight).
        "B": [([2 * bsf], 1.0), ([4 * bsf], 1.0), ([bsf], 0.5)],
        # OR: the defect is stationary in the load zone, so there is no 1x
        # modulation and no sidebands: plain BPFO and 2xBPFO lines.
        # 3xBPFO is NOT used: BPFI + BPFO = Nb, so 3xBPFO (10.75x) lies within
        # 1 % of 2xBPFI (10.83x) and would turn an IR fault into OR evidence.
        # Weights 1.0 / 0.5 for the same harmonic-decay argument as IR.
        "OR": [([bpfo], 1.0), ([2 * bpfo], 0.5)],
    }


# Logit row of each class in the harmonic layer (head maps row c -> logit c+1).
ROW = {"IR": 0, "B": 1, "OR": 2}


def slot_bins(orders, fr):
    """Envelope-spectrum bins of a slot: union over its frequencies of
    |f - f0| <= 1 % f0 + 1 Hz (1 % = slip / speed uncertainty and the
    approximate kinematics of real bearings; 1 Hz = half the 2 Hz Hann
    main lobe of a 0.5 s window)."""
    idx = set()
    for mult in orders:
        f0 = mult * fr
        idx.update(np.where(np.abs(FGRID - f0) <= 0.01 * f0 + 1.0)[0].tolist())
    return sorted(idx)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank: channel 2k = +h_k, 2k+1 = -h_k (as v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]          # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y) + relu(-y) = |y| (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier projections in NPH phases, Hann window, DC removed (as v1)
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
        # 5) bin selection: one slot per (class, harmonic group)
        tpl = templates()
        slots, owner, wts = [], [], []
        for c in ["IR", "B", "OR"]:
            for orders, wt in tpl[c]:
                idx = slot_bins(orders, fr)
                if not idx:            # line above the 600 Hz envelope grid:
                    continue           # drop it, the weights renormalise below
                slots.append(idx)
                owner.append(ROW[c])
                wts.append(wt)
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # pad by repeating
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # 6) weighted mean of harmonic z-scores per class (weights sum to 1
        #    per class, so a class score is on the same z scale as TAU).
        H = np.zeros((3, len(slots)))
        for s, (r, wt) in enumerate(zip(owner, wts)):
            H[r, s] = wt
        H /= H.sum(axis=1, keepdims=True)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 7) logits: Normal = constant TAU (z = 3, the a-priori alarm level of
        #    v1, kept so its zero-false-alarm record is preserved); each fault
        #    logit = its class score.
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
        e = self.pool(self.absum(y))                    # (B, K, L) envelopes
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score per band
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
