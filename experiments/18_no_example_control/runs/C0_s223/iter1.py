"""iter1: v1 (t2w_base.HandNet) plus an extra ball-fault (B) evidence channel.

Front end (band-pass bank -> |.| -> envelope -> envelope spectrum -> z-score per band)
and the IR / OR / Normal paths are exactly those of v1. Only the B score changes:

    B = max( v1 weighted mean over {BSF, 2xBSF, 4xBSF},
             W_SINGLE * z of the strongest "clean" ball-family line )

Physics behind the extra channel (see REASONING_iter1.md):
  * A ball defect strikes the inner and outer race once each per ball-spin turn, but the
    ball also spins about a wandering axis and travels in and out of the load zone with
    the cage. Its impacts are intermittent, so its envelope spectrum often shows ONE
    strong ball-family line (usually 2xBSF, sometimes BSF or a cage sideband 2xBSF+-FTF)
    instead of a full harmonic series. v1 averages 3 harmonics with weights 1/1/0.5,
    so a lone 2xBSF line needs z >= 7.5 and a lone BSF line z >= 15 to reach TAU.
  * Ball motion has more slip than race passage (skidding of the spinning ball), so the
    search window for ball lines is widened from 1 % to SLIP_B.
  * Only lines that cannot be confused with IR, OR or shaft lines are used for the
    single-line channel, decided from fault_orders() at construction (geometry-portable).
"""
import numpy as np
import torch
import torch.nn as nn

from t2w_base import HandNet, fault_orders, templates, FGRID, TAU, WIN, FENV

# Hann window of the envelope spectrum: main lobe extends to +-2/T, and at +-1/T its
# amplitude is already halved (-6 dB). A foreign line kept at least 1/T outside a ball window
# reaches it at <= half amplitude, so to fake a lone-line alarm (z >= 1.5*TAU, see W_SINGLE) it
# would itself need z >= 3*TAU, at which point its own class (IR/OR) is already far above TAU.
T_WIN = WIN / 48000.0
LOBE = 1.0 / T_WIN                     # = 2 Hz for 0.5 s windows

# Rolling-element slip: race-passage frequencies slip ~1 %, ball spin slips more
# (skidding of the ball about its own axis); textbook range is 1-2 %. Use the upper value.
SLIP_B = 0.02

# A lone line is weaker evidence than a full harmonic family, so it must clear a higher bar
# than the v1 family threshold TAU: it must exceed the largest peak that noise alone puts
# ANYWHERE in a healthy 5-600 Hz envelope band. v1's report on healthy windows gives a mean
# per-band maximum z of at most 4.2 (noisiest band, ~600 bins searched), i.e. about 1.4*TAU.
# Ball windows hold only a few bins, so their own noise maximum is lower still. Requiring
# z >= 1.5*TAU = 4.5 puts the lone-line bar above the whole-spectrum noise maximum:
# W_SINGLE * z >= TAU  <=>  z >= 1.5*TAU.
W_SINGLE = 1.0 / 1.5

# Highest envelope frequency examined (top of FGRID).
FMAX = float(FGRID[-1])


def ball_candidates(o):
    """Ball-family orders (multiples of shaft speed): harmonics of BSF and the cage (FTF)
    sidebands of 2xBSF and 4xBSF (the defective ball rides with the cage, so its impact
    amplitude is modulated at FTF)."""
    c = [k * o["bsf"] for k in range(1, 7)]
    for k in (2, 4):
        c += [k * o["bsf"] - o["ftf"], k * o["bsf"] + o["ftf"]]
    return c


def foreign_lines(o, fr):
    """Lines (Hz) that IR, OR or the shaft can put in the envelope spectrum, up to FMAX,
    each with its own frequency uncertainty (Hz).
    IR: n*BPFI and its +-1x shaft sidebands (inner race rotates through the load zone);
    OR: n*BPFO. Both are race-passage lines: 1 % slip, as in v1.
    Shaft: n*fr (unbalance/looseness harmonics) and the FTF fundamental (cage): these are
    kinematically locked to the measured speed, so no slip; only the 1 Hz grid step."""
    lines, unc = [], []
    n = 1
    while n * fr <= FMAX + 10:
        for f in (n * o["bpfo"] * fr, n * o["bpfi"] * fr,
                  (n * o["bpfi"] - 1) * fr, (n * o["bpfi"] + 1) * fr):
            lines.append(f); unc.append(0.01 * f + 1.0)
        lines.append(n * fr); unc.append(1.0)
        n += 1
    lines.append(o["ftf"] * fr); unc.append(1.0)
    return np.array(lines), np.array(unc)


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)                  # v1 weights, unchanged
        fr = rpm / 60.0
        o = fault_orders()
        F = len(FGRID)

        # --- clean ball lines for the single-line channel ---
        foreign, unc = foreign_lines(o, fr)
        slots = []
        for mult in ball_candidates(o):
            f0 = mult * fr
            tol = SLIP_B * f0 + 1.0                # slip + 1 Hz grid quantisation (as v1)
            if f0 + tol > FMAX or f0 - tol < FGRID[0]:
                continue
            # reject if any foreign line, anywhere inside its own uncertainty, could leak into
            # this window: separation must exceed both uncertainties plus the Hann half-amplitude point (1/T).
            if np.any(np.abs(foreign - f0) < tol + unc + LOBE):
                continue
            idx = np.where(np.abs(FGRID - f0) <= tol)[0]
            if len(idx):
                slots.append(idx)
        self.n_single = len(slots)
        S = max([len(s) for s in slots] + [1])
        self.S1 = S
        G = np.zeros((max(len(slots), 1) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # one-hot, pad by repetition
        self.gather1 = nn.Linear(F, G.shape[0], bias=False)
        with torch.no_grad():
            self.gather1.weight.copy_(torch.tensor(G, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def scores(self, x):
        b = self.base
        y = torch.relu(b.fb(x))
        e = b.pool(b.absum(y))
        z = torch.relu(b.fourier(e))
        B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), 8, 8).view(B, K, b.F)
        zs = b.norm(m)                                        # z-score per band (v1)
        g = b.gather(zs).view(B * K, 1, -1)
        g = b.slotmax(g).view(B, K, b.nh)
        sc = b.harm(g)                                        # (B, K, 3): v1 IR / B / OR
        if self.n_single:
            g1 = self.gather1(zs).view(B * K, 1, -1)
            g1 = nn.functional.max_pool1d(g1, self.S1, self.S1).view(B, K, -1)
            single = W_SINGLE * g1.max(dim=2).values          # strongest clean ball line
            sc = torch.cat([sc[..., :1], torch.maximum(sc[..., 1:2], single.unsqueeze(-1)),
                            sc[..., 2:]], dim=-1)
        return sc.max(dim=1).values                           # best band (v1)

    def forward(self, x):
        return self.base.head(self.scores(x))                 # Normal = TAU, faults = scores
