"""iter2: iter1 (v1 + IR template) + explaining-away of the 3xBPFO / 2xBPFI collision.

Unchanged from iter1: filter bank, rectification, envelope at 1500 Hz, Fourier projections,
per-band z-score, IR / B / OR templates, Normal logit = TAU.  B and OR logits are v1's.
New (iter2): the 2xBPFI line of the IR template is kinematically almost on top of 3xBPFO
(ratio 2*BPFI / (3*BPFO); 10.83x vs 10.76x shaft for the 6205, i.e. 0.7 %, inside the 1 % + 1 Hz
slot tolerance), so an outer-race fault with a rich harmonic series would feed the IR score.
The IR score now subtracts, with the same weight it gives to 2xBPFI, the (rectified) z-score at
the BPFO fundamental in the same band: see `inhibition()` below.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU)


def templates():
    """(class, [(multiple of shaft speed, weight)]).

    B and OR: identical to v1 (behaviour on those classes preserved).
    IR (new): a spall on the inner race is struck BPFI times per shaft revolution, so the
    envelope spectrum shows BPFI and its 2nd harmonic (impulse train is not sinusoidal ->
    harmonics; same 1:1 weighting as the OR template for BPFO / 2xBPFO). Because the inner
    race rotates with the shaft, the defect passes through the load zone once per revolution
    and the impacts are amplitude-modulated at the shaft rate: this puts a line at 1x shaft in
    the envelope. Among the three bearing faults only IR is shaft-modulated (OR is fixed, B is
    modulated at FTF), so 1x is IR-specific supporting evidence. It is given half weight
    (like the BSF fundamental in the B template) because 1x can also come from unbalance or
    looseness, so on its own it may contribute at most 0.5/2.5 = 20 % of the IR score.
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (2 * o["bpfi"], 1.0), (1.0, 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 1.0)],
    }


def inhibition(fr, tpl):
    """Explaining-away weights: list of (target class, target harmonic multiple, source multiple).

    The collision is computed from the geometry, not hard-coded: for every IR template line we
    look for an outer-race harmonic k*BPFO (k = 1..4) that falls inside that line's slot
    tolerance (1 % + 1 Hz, same rule as the slots).  If one does, the envelope energy in that
    slot is ambiguous.  For a periodic train of resonance-ringing impacts (OR fault) the envelope
    spectrum lines decay with harmonic order (finite pulse width + speed jitter that smears the
    k-th harmonic k times more), so z(k*BPFO) <= z(BPFO): the OR series can explain at most
    relu(z(BPFO)) of that slot.  We therefore remove exactly that amount, with the same weight the
    template gives to the colliding line.  On a true IR fault BPFO carries no energy (z ~ 0), so
    the IR score is essentially untouched; on an OR fault the 3xBPFO leak is cancelled.
    """
    o = fault_orders()
    out = []
    for mult, _ in tpl["IR"]:
        f0 = mult * fr
        tol = 0.01 * f0 + 1.0
        for k in range(1, 5):
            if k > 1 and abs(k * o["bpfo"] * fr - f0) <= tol:
                out.append(("IR", mult, o["bpfo"]))
                break
    return out


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank (as v1): channel 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+h) + relu(-h) = |y|  (rectification)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections in NPH phases, DC removed (as v1)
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
        # 5) bin selection: per (class, harmonic) S one-hot slots
        tpl = templates()
        order = ["IR", "B", "OR"]
        slots, harm_w = [], []
        for c in order:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                # tolerance = 1 % slip/speed uncertainty of the kinematic frequency
                # + 1 Hz (= FGRID resolution), same rule as v1
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            # weights normalised to sum 1 -> score is a weighted mean z, comparable to TAU
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        # harmonic sum: row 0 = IR, row 1 = B, row 2 = OR
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 5b) explaining-away (iter2): score[c] -= w(c, colliding line) * relu(z at source line)
        #     where the source line is the BPFO slot of the OR template (same band).
        slot_of = {}
        s = 0
        for c in order:
            for mult, _ in tpl[c]:
                slot_of[(c, round(mult, 9))] = s
                s += 1
        Inh = np.zeros((3, len(slots)))
        for c, mult, src in inhibition(fr, tpl):
            ci = order.index(c)
            j_tgt = slot_of[(c, round(mult, 9))]
            j_src = slot_of[("OR", round(src, 9))]
            Inh[ci, j_src] -= H[ci, j_tgt]          # same normalised weight as the colliding line
        self.inhib = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = constant TAU (a fault must reach a mean z of TAU to win);
        #    IR/B/OR = their template score (identity), exactly as v1 did for B/OR.
        self.head = nn.Linear(3, 4)
        Wh = np.zeros((4, 3)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(3):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.inhib, Inh), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # per-band z-score
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g) + self.inhib(torch.relu(g))   # template sum - explained-away part
        sc = sc.max(dim=1).values                       # best band
        out = self.head(sc)
        return (out, sc) if return_scores else out
