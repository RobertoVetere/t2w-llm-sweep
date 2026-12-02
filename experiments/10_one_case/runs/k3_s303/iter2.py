"""iter2: v1 (t2w_base.HandNet) + the bearing-excitation gate of iter1, with the
IR/OR-vs-B decision rule rewritten so that it uses v1's own detection criterion
(z > TAU) instead of an ad-hoc offset, and so that v1 is reproduced *exactly*
(logits included) whenever the gate is closed.

Physics recap (unchanged from iter1):
  A bearing defect injects impacts that excite the structural resonances of
  bearing/housing (kHz), while rotor-dynamic vibration (1x..~30x shaft, line
  frequency) stays below ~1 kHz and is unchanged by a bearing defect.
      R = 20*log10( mean|x_HF| / mean|x_LF| )      [dB], split at 1 kHz
      A = KAPPA * relu(R - R0)                      excess bearing excitation
  R is dimensionless, independent of speed, geometry and sensor gain.

Decision rule (new in iter2):
      g      = clamp(A / A_OPEN, 0, 1)              gate opening, 0..1
      Normal = TAU
      IR     = s_IR + A
      OR     = s_OR + A
      B      = max(s_B, g * TAU) + A
  - Gate closed (A = 0): g = 0, B = s_B -> every logit equals v1's logit.
  - Gate open (A >= A_OPEN): the window is faulty (all fault logits >= TAU + A > TAU).
    It is IR or OR only if v1's envelope test for that class passes on its own
    terms (s > TAU, v1's 3-sigma criterion); otherwise B, the fault whose impact
    train is by physics the least periodic (ball spin axis wanders, the defect
    alternates between races, cage modulation smears the line).
  - Anything v1 called IR/OR/B (s > TAU and highest) keeps its label: all fault
    logits shift by the same A and the B floor g*TAU <= TAU is below the winner.
All fault frequencies come from t2w_base.fault_orders() through v1's templates;
the gate itself uses no fault frequency.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import HandNet, FS, WIN, TAU, fault_orders  # noqa: F401  (fault_orders feeds HandNet's templates)

F_SPLIT = 1000.0   # Hz. ISO 10816 evaluates machine-running vibration in 10-1000 Hz; rotor-dynamic
                   # forces (1x..~30x shaft for 600-3600 rpm machines) live below it, impact-excited
                   # structural resonances of rolling bearings (typically 2-20 kHz) live above it.
NT = 1023          # FIR length: transition width ~ 4*FS/NT ~ 190 Hz << F_SPLIT, so the split is sharp.
R0 = 7.0           # dB. HF amplitude > 2.2x the rotor-running amplitude (> 5x in power) cannot come
                   # from rotor dynamics, which do not reach the kHz resonances; a healthy bearing's
                   # HF background (roughness, noise) is at most comparable to rotor vibration (0-5 dB).
                   # Chosen by inspection between healthy (~3-4 dB) and faulty (>12 dB) windows.
KAPPA = 1.0        # logit units per dB above R0: 1 dB of excess HF ~ 1 sigma of envelope evidence,
                   # so A is on the same scale as v1's z-scores.
A_OPEN = 1.0       # The gate opens linearly over 1 dB (= 1 logit unit), the resolution with which a
                   # 0.5 s amplitude ratio of broadband vibration can be trusted (random-error of a
                   # mean|x| estimate over ~1000 resonance cycles is << 1 dB, drift of sensor mounting
                   # response is ~1 dB). Above it the full v1 criterion TAU is demanded for IR/OR.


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
        out1, sc = self.v1(x, return_scores=True)        # v1 logits and envelope scores IR, B, OR
        A, r_db = self.gate(x)
        A = A.unsqueeze(1)
        g = torch.clamp(A / A_OPEN, 0.0, 1.0)            # gate opening
        s_ir, s_b, s_or = sc[:, 0:1], sc[:, 1:2], sc[:, 2:3]
        normal = out1[:, 0:1]                            # = TAU (v1's constant Normal logit)
        b = torch.maximum(s_b, g * TAU) + A
        out = torch.cat([normal, s_ir + A, b, s_or + A], dim=1)
        return (out, sc, r_db) if return_scores else out
