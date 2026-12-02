"""iter1: v1 (t2w_base.HandNet) + an "unexplained impulsiveness" ball-fault detector.

v1 only looked for ball faults through lines at BSF, 2xBSF, 4xBSF of the envelope
spectrum. A ball defect rarely produces clean BSF lines: the ball's spin axis wanders,
so the defect hits the races only intermittently and at irregular instants. The
signal becomes impulsive (high kurtosis in the resonance bands) but its envelope has
no strong periodic line; at most a weak, smeared line appears (in these windows near
BPFO, which fooled v1 into OR).

Outer- and inner-race defects are at a fixed place on a race: every rolling element
hits them, so their impacts are strictly periodic (BPFO / BPFI, slip of 1-2 %) and
their impulsiveness is "explained" by strong race lines.

New ball evidence, per band, max over bands:
    k     = excess kurtosis of the band-passed signal (0 for Gaussian background)
    R     = strongest race-line score of v1 = max(score_IR, score_OR)
    ball_imp = TAU + BETA*min(k - K_THR, K_SAT) - GAMMA*relu(R - TAU)
B logit = max(v1 ball score, ball_imp). Normal, IR and OR logits are exactly v1's.
All fault frequencies come from t2w_base.fault_orders() through HandNet/templates().
"""
import torch, torch.nn as nn
from t2w_base import HandNet, NPH, TAU

# K_THR: healthy machinery vibration is the sum of many small random contacts ->
# Gaussian, kurtosis 3 (excess 0). Classical condition-monitoring rule: kurtosis > 4
# means repetitive impacting. Hence excess-kurtosis threshold 1.
K_THR = 1.0
# BETA: 1 unit of excess kurtosis = 0.25 z-units of ball evidence (a 4:1 exchange
# rate between the two scales). Excess kurtosis of an impact train grows like
# (inter-impact time / impulse duration), i.e. it easily reaches 5-10 for any
# impacting fault, while envelope-line z-scores of v1 live in 0-10; the factor 1/4
# maps the kurtosis range onto the same few z-units, so that impulsiveness alone
# only beats a *weak* race line (z ~ 3-4) and never a clear one.
BETA = 0.25
# GAMMA: "explaining away". Every z-unit by which a race line (IR or OR) exceeds the
# alarm level TAU is evidence that the impacts are periodic at a race frequency, and
# cancels one z-unit of ball evidence (same units -> natural weight 1).
GAMMA = 1.0
# K_SAT: kurtosis beyond moderate values only says how isolated/clean the impacts
# are (duty cycle, SNR), not which part is damaged (a clean inner-race train reaches
# excess kurtosis 20+). So the ball evidence from impulsiveness is capped at
# BETA*K_SAT = 2 z-units above the alarm level. With GAMMA = 1 this cap means:
# TAU + 2 - (R - TAU) < R  <=>  R > TAU + 1, i.e. any race line with z > TAU + 1 = 4
# always beats impulsiveness-based ball evidence (v1's IR/OR decisions with a clear
# line are untouched; only marginal race lines 3 < z < 4 can be re-read as ball).
K_SAT = 2.0 / BETA


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)          # v1 weights, all from fault_orders()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):                                 # x: (B, 1, 24000)
        b = self.base
        yf = b.fb(x)                                      # (B, 2K, T): +h_k, -h_k
        y = torch.relu(yf)
        e = b.pool(b.absum(y))                            # envelope (B, K, L)
        z = torch.relu(b.fourier(e))
        Bn, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(Bn * K, 1, -1), NPH, NPH).view(Bn, K, b.F)
        zs = b.norm(m)                                    # z-scored envelope spectrum
        g = b.gather(zs).view(Bn * K, 1, -1)
        g = b.slotmax(g).view(Bn, K, b.nh)
        sc = b.harm(g).max(dim=1).values                  # v1 scores (IR, B, OR)
        out = b.head(sc)                                  # v1 logits [N, IR, B, OR]

        # excess kurtosis of each band-passed signal (channel 2k is +h_k)
        yb = yf[:, 0::2]
        m2 = (yb ** 2).mean(-1)
        m4 = (yb ** 4).mean(-1)
        kex = (m4 / (m2 ** 2 + 1e-20) - 3.0).max(dim=1).values          # (B,)
        race = torch.maximum(sc[:, 0], sc[:, 2])          # strongest race-line score
        ball_imp = TAU + BETA * torch.clamp(kex - K_THR, max=K_SAT) - GAMMA * torch.relu(race - TAU)

        ball = torch.maximum(out[:, 2], ball_imp)
        return torch.cat([out[:, :2], ball[:, None], out[:, 3:]], dim=1)
