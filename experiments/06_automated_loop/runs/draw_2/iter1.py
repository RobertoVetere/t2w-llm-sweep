"""iter1: hand-written bearing-fault network, second version.

Same physical front end as v1 (band-pass bank -> rectification -> envelope ->
Fourier magnitude -> z-score of the envelope spectrum per band), with three
physics-motivated changes:

  1. Impulsiveness gate (band kurtosis). A localized defect of any kind makes the
     vibration a train of short impacts, which is non-Gaussian; healthy rolling noise
     plus shaft tones is Gaussian-or-sub-Gaussian. Excess kurtosis is scale-free, so it
     transfers between machines. When the signal is impulsive the "Normal" logit is
     withdrawn: a fault is present, the only question is where.
  2. Race scores use the fundamental line (the strongest line of a periodic impact
     train), plus, for the inner race, the +/-1x shaft sidebands (inner race rotates
     through the load zone -> amplitude modulation at shaft speed). v1 averaged the
     fundamental with weak harmonics and diluted real detections.
  3. Ball score uses the two ball-specific mechanisms -- 2xBSF (defect strikes both
     races once per spin revolution) and FTF (damaged ball enters/leaves the load zone
     once per cage revolution) -- with a one-sided slip tolerance, plus a "diagnosis
     by elimination" prior when impulsive: a ball defect rotates in and out of the
     contact track, so its lines are smeared and weak; impulsiveness that is not
     explained by a dominant race line is attributed to the ball.
All fault frequencies come from t2w_base.fault_orders().
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS,
                      FGRID, NPH, TAU)

# --- constants, each with its physical justification -------------------------------
# Race-line tolerance: kinematic race frequencies are precise to ~1 % (outer race is
# fixed, cage slip is small); +1 Hz covers the half-width of the 2 Hz bin of a 0.5 s
# window. Same as v1.
RACE_REL_TOL, ABS_TOL_HZ = 0.01, 1.0
# Ball/cage tolerance: slip can only make balls and cage turn SLOWER than the no-slip
# kinematics, never faster, and ball-spin is the least certain bearing frequency
# (contact angle, sliding in and out of the load zone). Typical slip 1-3 %; allow 4 %
# below the kinematic value and only the generic 1 % above.
SLIP_LOW, SLIP_HIGH = 0.04, 0.01
# IR shaft-sideband weight: sidebands are a secondary (modulation) effect of the same
# impacts, so they count half as much as the carrier line.
W_IR_SB = 0.5
# Kurtosis gate. Gaussian noise: excess kurtosis 0, estimator s.d. ~ sqrt(24/N_eff)
# with N_eff ~ 2*bandwidth*T >= 2000 -> s.d. <= 0.11. Pure tones give -1.5. So
# K > 1 (~9 s.d.) cannot come from noise + tones: it needs transients. K >= 3
# (raw kurtosis >= 6) is the classic "clearly impulsive" bearing-damage level.
K0, K1 = 1.0, 3.0
# Ball prior when impulsive (in units of envelope z, i.e. noise s.d.): a race fault
# must show a line ~1.5 s.d. above the ball evidence before the impacts are blamed on
# a race. 1.5 s.d. is the usual margin between "a peak" and "the dominant peak" in a
# z-scored spectrum whose null maxima over a few bins sit at ~1-2 s.d.
BETA_B = 1.5
EPS = 1e-12


def _mask(fr, mult, lo_tol, hi_tol):
    """Boolean mask of FGRID bins compatible with frequency mult*fr."""
    f0 = mult * fr
    lo = f0 * (1 - lo_tol) - ABS_TOL_HZ
    hi = f0 * (1 + hi_tol) + ABS_TOL_HZ
    m = (FGRID >= lo) & (FGRID <= hi)
    if not m.any():                                  # always keep the nearest bin
        m[np.argmin(np.abs(FGRID - f0))] = True
    return m


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        self.K = K
        fr = rpm / 60.0
        o = fault_orders()

        # 1) band-pass bank in +h/-h pairs (ReLU pair -> |y|, difference -> y)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]               # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)   # (+) + (-) = |y|
        a = np.zeros((K, 2 * K, 1))
        self.sig = nn.Conv1d(2 * K, K, 1, bias=False)     # (+) - (-) = y
        s = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
            s[k, 2 * k, 0], s[k, 2 * k + 1, 0] = 1.0, -1.0
        # 2) low-pass + decimation of the envelope to FS/POOL
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        # 3) Fourier projections at NPH phases (Hann, DC removed) -> |.| via max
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score per band

        # 4) frequency windows (one row of masks per evidence line)
        race = lambda m: _mask(fr, m, RACE_REL_TOL, RACE_REL_TOL)
        ball = lambda m: _mask(fr, m, SLIP_LOW, SLIP_HIGH)
        lines = [
            race(o["bpfi"]),            # 0 IR carrier
            race(o["bpfi"] - 1.0),      # 1 IR lower 1x sideband
            race(o["bpfi"] + 1.0),      # 2 IR upper 1x sideband
            race(o["bpfo"]),            # 3 OR carrier
            ball(2 * o["bsf"]),         # 4 ball: defect hits both races per spin rev.
            ball(o["ftf"]),             # 5 ball: load-zone modulation at cage speed
        ]
        # BSF fundamental deliberately not used: a symmetric ball defect produces 2xBSF;
        # BSF itself (2.36x) also coincides with the BPFI-3x sideband family.
        M = np.stack(lines).astype(np.float32)
        # additive mask: 0 inside the window, -1e4 outside, then max over bins
        self.register_buffer("linemask", torch.tensor((M - 1.0) * 1e4))

        # 5) class scores are formed in forward():
        #   IR = z(BPFI) + W_IR_SB*max(z(BPFI-1x), z(BPFI+1x)); OR = z(BPFO);
        #   B  = max(z(2xBSF), z(FTF)) + BETA_B*g;  Normal = TAU*(1-g)
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
            self.sig.weight.copy_(torch.tensor(s, dtype=torch.float32))
            self.fourier.weight.copy_(torch.tensor(P, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):           # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        # --- impulsiveness: excess kurtosis of each band-passed signal -----------
        b = self.sig(y)                                   # (B, K, T)
        m2 = (b * b).mean(-1)
        m4 = (b ** 4).mean(-1)
        kurt = m4 / (m2 * m2 + EPS) - 3.0                 # (B, K)
        kmax = kurt.max(dim=1).values
        g = torch.clamp((kmax - K0) / (K1 - K0), 0.0, 1.0)   # 0 = Gaussian, 1 = impacts

        # --- envelope spectrum, z-scored per band ---------------------------------
        e = self.pool(self.absum(y))                      # (B, K, L)
        z = torch.relu(self.fourier(e))
        Bn, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(Bn * K, 1, -1), NPH, NPH).view(Bn, K, self.F)
        zs = self.norm(m)                                 # (B, K, F)
        # evidence for each line = best bin in its window, best band
        ev = (zs.unsqueeze(2) + self.linemask.view(1, 1, -1, self.F)).max(-1).values
        ev = ev.max(dim=1).values                         # (B, 6)

        s_ir = ev[:, 0] + W_IR_SB * torch.maximum(ev[:, 1], ev[:, 2])
        s_or = ev[:, 3]
        s_b = torch.maximum(ev[:, 4], ev[:, 5])

        normal = TAU * (1.0 - g)          # healthy prior withdrawn once impacts proven
        logits = torch.stack([normal, s_ir, s_b + BETA_B * g, s_or], dim=1)
        if return_scores:
            return logits, dict(kmax=kmax, g=g, ev=ev)
        return logits
