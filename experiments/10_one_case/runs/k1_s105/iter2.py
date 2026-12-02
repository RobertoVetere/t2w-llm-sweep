"""iter2: iter1 with the ball-fault (B) evidence grouped into two physical families.

Changes w.r.t. iter1 (B path only; Normal / IR / OR weights identical to v1):
  * Ball-spin family: BSF (defect strikes one race per spin) and 2xBSF (defect strikes both
    races per spin) are ALTERNATIVE manifestations of the same ball spin -- which one shows
    depends on defect symmetry -- so they share one slot (max over the union of their bins)
    instead of being averaged. Averaging penalised a real ball fault whenever the other
    harmonic was absent or masked by the IR/OR guard (with the 6205 geometry the 2xBSF slot
    lies within a Hann main lobe of BPFO+1x and is almost fully masked).
  * Downward tolerance of ball/cage lines = slip + speed-reading error (they add: the
    speed reading error moves every line, slip moves only ball/cage lines further down).
  * B score = mean of {cage (FTF), ball spin}: two independent mechanisms, equal weight.

iter1 notes (kept):

Same layers and same Normal / IR / OR paths as v1 (identical bins, identical weights),
so the IR and OR logits are bit-for-bit those of v1. Only the B slots change:

  * Cage modulation: a damaged ball enters and leaves the load zone once per cage
    revolution, so its impacts are amplitude-modulated at FTF -> envelope line at FTF.
  * Ball spin with slip: rolling elements and cage always run slower than kinematics
    (slip, contact-angle/pitch uncertainty), never faster -> the BSF-family slots are
    widened only downward by SLIP.
  * Guard: any B bin lying inside the Hann main lobe of an IR/OR/shaft line is removed,
    so a B score can never be fed by the leakage of an IR or OR signature (this keeps
    v1's IR/OR behaviour when a B slot happens to sit near BPFO+1x etc.).
All frequencies come from t2w_base.fault_orders(); nothing is fitted.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID,
                      NPH, TAU)

T_WIN = WIN / FS                 # 0.5 s analysis window
# Hann main lobe half-width = 2 / T. A line closer than this to a B bin leaks into it.
GUARD_HZ = 2.0 / T_WIN           # 4 Hz
# Ball/cage slip: literature quotes 1-3 % for rolling elements under load; the BSF formula
# also depends on an effective pitch / contact angle that is uncertain by a few %. Take the
# upper end, 3 %, and apply it only downward (slip can only slow the balls / cage).
SLIP = 0.03
SYM_TOL = 0.01                   # v1 tolerance for race lines (speed estimate ~1 %)
# Ball/cage lines: speed-reading error (SYM_TOL, either sign) and slip (SLIP, downward only)
# are independent and add, so the worst downward offset is SLIP + SYM_TOL.
B_DOWN = SLIP + SYM_TOL
GRID_HZ = 1.0                    # +-1 Hz: half the 1 Hz grid step plus rounding margin (as v1)


def templates():
    """(class, [(weight, [orders sharing one slot], rel_tol_down, rel_tol_up)]).
    Orders listed together form ONE slot (max over the union of their bins): they are
    alternative manifestations of one mechanism, so whichever is present counts."""
    o = fault_orders()
    return {
        # IR and OR: exactly v1 (one order per slot, symmetric 1 % tolerance, same weights)
        "IR": [(1.0, [o["bpfi"]], SYM_TOL, SYM_TOL), (1.0, [3 * o["bpfi"]], SYM_TOL, SYM_TOL),
               (0.5, [o["bpfi"] - 1], SYM_TOL, SYM_TOL), (0.5, [o["bpfi"] + 1], SYM_TOL, SYM_TOL)],
        "OR": [(1.0, [o["bpfo"]], SYM_TOL, SYM_TOL), (1.0, [2 * o["bpfo"]], SYM_TOL, SYM_TOL)],
        # B: two independent mechanisms, equal weight.
        #  - cage: the damaged ball is carried through the load zone once per cage turn
        #    -> impacts amplitude-modulated at FTF.
        #  - ball spin: defect strikes one race (BSF, asymmetric defect) or both races
        #    (2xBSF) per spin -> one slot over both. 4xBSF stays out (soft impacts of a
        #    rolling defect, high harmonics decay). FTF sidebands of n*BSF stay out: they
        #    are weaker than the carrier they modulate, so they add bins (noise maxima)
        #    without adding evidence the carrier slot does not already give.
        "B": [(1.0, [o["ftf"]], B_DOWN, SYM_TOL),
              (1.0, [o["bsf"], 2 * o["bsf"]], B_DOWN, SYM_TOL)],
    }


def protected_orders():
    """Lines that belong to IR, OR or the shaft; B bins must stay a main lobe away."""
    o = fault_orders()
    lines = [k for k in range(1, 5)]                           # shaft 1x..4x (unbalance, misalignment, looseness)
    for n in range(1, 4):
        lines += [n * o["bpfi"] + k for k in range(-2, 3)]     # IR: BPFI harmonics, AM sidebands at +-1x, +-2x
        lines += [n * o["bpfo"] + k for k in range(-1, 2)]     # OR: BPFO harmonics, weak +-1x sidebands
    return [l for l in lines if l > 0]


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) filter bank +h/-h  (identical to v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) pair sum = |y|
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) low-pass + decimation -> envelope at 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Hann-windowed Fourier projections, DC removed (identical to v1)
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
        # 5) bin selection
        tpl = templates()
        prot_hz = np.array(protected_orders()) * fr
        slots, harm_w = [], []
        for c in ["IR", "B", "OR"]:
            hw = []
            for wt, mults, tdn, tup in tpl[c]:
                ok = np.zeros(len(FGRID), dtype=bool)
                for mult in mults:
                    f0 = mult * fr
                    ok |= (FGRID >= f0 * (1 - tdn) - GRID_HZ) & (FGRID <= f0 * (1 + tup) + GRID_HZ)
                if c == "B":
                    # remove bins within one Hann main-lobe half-width of an IR/OR/shaft line
                    near = np.abs(FGRID[:, None] - prot_hz[None, :]).min(1) < GUARD_HZ
                    ok &= ~near
                idx = np.where(ok)[0]
                if len(idx) == 0:          # harmonic outside grid or fully masked: drop it
                    continue
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))   # weighted mean of surviving harmonics
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((3, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), 3, bias=False)
        # 6) logits: Normal = TAU (z = 3, a-priori detection threshold, as v1)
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

    def forward(self, x, return_scores=False):
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))
        z = torch.relu(self.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)
        g = self.slotmax(self.gather(zs).view(B * K, 1, -1)).view(B, K, self.nh)
        sc = self.harm(g).max(dim=1).values
        out = self.head(sc)
        return (out, sc) if return_scores else out
