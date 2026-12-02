"""iter1: v1 (t2w_base.HandNet) + a physical "bearing-excitation" gate.

Why: v1 only declares a fault when the envelope spectrum shows a clean periodic
peak (z > TAU) at a fault order. Ball faults rarely give such a peak: the ball
spins about a wandering axis, so its defect strikes the races irregularly and
the impact train is smeared and modulated by the cage (FTF). What a ball fault
*does* reliably do is inject impacts that excite the structural resonances of
the bearing/housing (kHz range), while the rotor-dynamic vibration (unbalance,
misalignment, line-frequency, shaft harmonics, all below ~1 kHz) is unchanged.

New evidence A (dimensionless, speed/geometry independent):
    R  = 20*log10( mean|x_HF| / mean|x_LF| )    [dB]
         x_LF: 0-1000 Hz (ISO 10816 machine-running band), x_HF: >1000 Hz
    A  = KAPPA * relu(R - R0)
Logits:
    Normal = TAU                                    (as v1)
    IR     = s_IR + A                               (v1 score + gate)
    OR     = s_OR + A
    B      = max(s_B, TAU - EPS) + A
=> If A == 0 the decision is exactly v1's (the B floor TAU-EPS stays below
   Normal=TAU, so it can never change the argmax).
All fault frequencies come from t2w_base.fault_orders() through v1's templates;
the new gate uses no fault frequency at all.
=> If A > EPS the window is declared faulty; it is IR/OR only if v1's envelope
   score for that class exceeds the ball floor (i.e. is essentially at v1's own
   3-sigma criterion), otherwise B, the fault type that by physics has no clean
   envelope line. Any window v1 already classified as IR/OR/B keeps its label,
   because all three fault logits are shifted by the same A and the floor
   TAU-EPS is below any score that beat TAU in v1.
"""
import math
import numpy as np
import torch, torch.nn as nn
from t2w_base import HandNet, FS, WIN, TAU, fault_orders  # noqa: F401  (fault_orders used by HandNet templates)

F_SPLIT = 1000.0   # Hz. ISO 10816 evaluates machine-running vibration in 10-1000 Hz;
                   # rotor-dynamic forces (1x..~30x shaft at 1700-1800 rpm) live below it,
                   # bearing-impact-excited structural resonances live above it.
NT = 1023          # FIR length: transition width ~ 4*FS/NT ~ 190 Hz << F_SPLIT, so the split is sharp.
R0 = 7.0           # dB. Threshold on HF/LF amplitude ratio. A healthy bearing's HF background
                   # (roughness, noise) is at most comparable to the rotor vibration (R ~ 0-5 dB);
                   # impacts raising HF amplitude to >2.2x the LF amplitude (+7 dB, i.e. >5x in
                   # power) cannot come from rotor dynamics, which do not reach the kHz resonances.
                   # Chosen by inspection between healthy (~3-5 dB) and faulty (>11 dB) windows.
KAPPA = 1.0        # logit units per dB above R0: 1 dB of excess HF ~ 1 sigma of envelope evidence,
                   # so A is on the same scale as v1's z-scores.
EPS = 0.1          # Tie-breaker: ball floor sits 0.1 z below TAU, much smaller than 1 z unit, so
                   # an IR/OR envelope match must be essentially at v1's 3-sigma level to win.


def lowpass(fc, n=NT):
    t = np.arange(n) - (n - 1) / 2
    h = 2 * fc / FS * np.sinc(2 * fc / FS * t) * np.hamming(n)
    return h / h.sum()                                   # unit DC gain


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.v1 = HandNet(rpm)                           # unchanged physics-written v1
        lp = lowpass(F_SPLIT)
        hp = -lp.copy(); hp[(NT - 1) // 2] += 1.0        # complementary high-pass: delta - lowpass
        # channels: +LF, -LF, +HF, -HF  ->ReLU-> pair sums = |LF|, |HF|
        self.split = nn.Conv1d(1, 4, NT, bias=False)
        w = np.zeros((4, 1, NT))
        w[0, 0], w[1, 0], w[2, 0], w[3, 0] = lp[::-1], -lp[::-1], hp[::-1], -hp[::-1]
        self.absum = nn.Conv1d(4, 2, 1, bias=False)
        a = np.zeros((2, 4, 1)); a[0, 0, 0] = a[0, 1, 0] = a[1, 2, 0] = a[1, 3, 0] = 1.0
        with torch.no_grad():
            self.split.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def gate(self, x):
        x = x - x.mean(dim=-1, keepdim=True)             # accelerometer DC carries no vibration
        m = self.absum(torch.relu(self.split(x))).mean(dim=-1)   # (B, 2): mean|LF|, mean|HF|
        r_db = 20.0 * torch.log10((m[:, 1] + 1e-12) / (m[:, 0] + 1e-12))
        return KAPPA * torch.relu(r_db - R0), r_db

    def forward(self, x, return_scores=False):
        _, sc = self.v1(x, return_scores=True)           # (B, 3): envelope scores IR, B, OR
        A, r_db = self.gate(x)
        A = A.unsqueeze(1)
        s_ir, s_b, s_or = sc[:, 0:1], sc[:, 1:2], sc[:, 2:3]
        normal = torch.full_like(s_ir, TAU)
        b = torch.clamp(s_b, min=TAU - EPS) + A
        out = torch.cat([normal, s_ir + A, b, s_or + A], dim=1)
        return (out, sc, r_db) if return_scores else out
