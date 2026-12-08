"""iter1: hand-written bearing diagnosis network (Text-to-Weights), successor of v1.

Same signal chain as t2w_base.HandNet (band-pass bank -> rectification -> envelope
-> envelope spectrum -> per-band z-score -> bins around fault frequencies ->
weighted harmonic sum -> max over bands -> logits). Changes vs v1:
  * v1 only wired the B (ball) template; the IR and OR rows of the harmonic layer
    were zero, so an inner-race fault could never win. iter1 adds an IR template
    (BPFI with its +-1x shaft sidebands) and an OR template (BPFO, 2xBPFO).
  * Harmonics that coincide (within the bin tolerance) with a harmonic of another
    class are dropped automatically, so templates stay separable for any geometry.
  * The B template, the Normal threshold TAU and all front-end weights are identical
    to v1, so B behaviour is unchanged.
All fault frequencies come from t2w_base.fault_orders().
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU)

HEADS = ["IR", "B", "OR"]          # logit rows 1, 2, 3; row 0 = Normal


def tolerance(f0):
    # Same bin tolerance as v1: 1 % speed uncertainty / slip plus 1 Hz grid step.
    return 0.01 * f0 + 1.0


def templates():
    """class -> [(multiple of shaft speed, weight)] candidate harmonics."""
    o = fault_orders()
    return {
        # Inner race: the defect rotates with the shaft and passes in and out of the
        # load zone once per revolution, so the BPFI line is amplitude-modulated by
        # 1x: energy appears at BPFI and at BPFI +- 1x. The fundamental carries weight
        # 1; each sideband 0.5 because modulation splits the sideband energy in two.
        # 2xBPFI is not used: for ball bearings 2*BPFI ~ 3*BPFO (BPFI+BPFO = Nb), so it
        # is not IR-specific (the collision rule below would drop it anyway).
        "IR": [(o["bpfi"], 1.0), (o["bpfi"] - 1.0, 0.5), (o["bpfi"] + 1.0, 0.5)],
        # Ball: kept exactly as in v1 (2xBSF dominant because a ball defect strikes
        # both races per spin revolution).
        "B": [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # Outer race: the defect is fixed in the load zone, impacts are unmodulated and
        # sharp, so BPFO and its 2nd harmonic are equally strong (same weighting logic
        # as the B template). 3xBPFO is a candidate but collides with 2xBPFI.
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0), (3 * o["bpfo"], 1.0)],
    }


def signature_lines():
    """class -> multiples of shaft speed where that fault can put energy: the first
    three harmonics of its fault frequency (plus the 1x sidebands for IR). Used only
    to detect overlaps between classes, not as template weights."""
    o = fault_orders()
    return {
        "IR": [k * o["bpfi"] + s for k in (1, 2, 3) for s in (-1.0, 0.0, 1.0)],
        # Ball: a spalled ball strikes inner and outer race once per spin revolution,
        # so the even multiples of BSF dominate; BSF itself appears through the cage
        # modulation. Odd multiples >1 are weak and are not reserved.
        "B": [k * o["bsf"] for k in (1, 2, 4)],
        "OR": [k * o["bpfo"] for k in (1, 2, 3)],
    }


def separable_templates(fr):
    """Drop every template harmonic whose bin window overlaps a signature line of
    another class (|f1 - f2| <= tol1 + tol2): such a line is not evidence for either."""
    tpl = templates()
    sig = signature_lines()
    out = {}
    for c, lst in tpl.items():
        keep = []
        for mult, wt in lst:
            f0 = mult * fr
            clash = any(abs(f0 - m2 * fr) <= tolerance(f0) + tolerance(m2 * fr)
                        for c2, l2 in sig.items() if c2 != c for m2 in l2)
            if not clash:
                keep.append((mult, wt))
        out[c] = keep
    return out


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass bank, channel 2k = +h_k, 2k+1 = -h_k (as v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) ReLU(+h)+ReLU(-h) = |y| (full-wave rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        # 4) Hann-windowed Fourier projections in NPH phases (max over phases ~ modulus)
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
        # z-score of each band's envelope spectrum (parameter-free)
        self.norm = nn.LayerNorm(F, elementwise_affine=False)
        # 5) bin selection: S one-hot slots per (class, harmonic); max = peak in window
        tpl = separable_templates(fr)
        slots, harm_w = [], []
        for c in HEADS:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                idx = np.where(np.abs(FGRID - f0) <= tolerance(f0))[0]
                if len(idx) == 0:          # outside the envelope grid: no evidence
                    continue
                slots.append(idx)
                hw.append(wt)
            # weighted mean of harmonic z-scores: score is on the same z scale as TAU
            harm_w.append(np.array(hw) / np.sum(hw) if hw else np.zeros(0))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((len(HEADS), len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), len(HEADS), bias=False)
        # 6) logits: Normal = constant TAU (z = 3, the classical 3-sigma line chosen a
        #    priori in v1); each fault logit = its template score, so a fault wins only
        #    when its harmonic evidence exceeds 3 sigma and beats the other templates.
        self.head = nn.Linear(len(HEADS), 4)
        Wh = np.zeros((4, len(HEADS))); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(len(HEADS)):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values          # best band per class
        out = self.head(sc)
        return (out, sc) if return_scores else out
