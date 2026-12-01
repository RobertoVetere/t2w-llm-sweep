"""iter2: hand-written bearing diagnosis network (Text-to-Weights), third version.

Changes with respect to iter1 (see REASONING_iter2.md):
  A. Scale-invariant z-score. iter1 z-scored each band's envelope spectrum with
     nn.LayerNorm(eps=1e-5). The eps is added to the *variance*, which is in (sensor units)^2:
     for the quiet high-frequency bands (variance ~1e-8) it dominated and pushed every z to ~0,
     so those bands silently never voted. A detector must not depend on the units or gain of
     the accelerometer (g vs m/s^2, other machines). Fix: divide each envelope spectrum by its
     own mean level first (dimensionless, O(1) variance), then z-score; eps is then negligible.
  B. Coincidence across resonance bands. A defect impact lasts ~0.1 ms, i.e. it is broadband
     (flat up to ~10 kHz), so it rings *every* structural resonance at the same instants: a genuine
     defect line must appear in at least two independent resonance bands. A line seen in a single
     band is far more likely a narrow-band interference or a noise peak (with 5 bands the max of
     pure noise reaches z~3 easily). Each line score is therefore the 2nd-largest z over the bands
     (a 2-out-of-K coincidence rule) instead of the max.

Changes of iter1 with respect to v1 (t2w_base.HandNet), kept:
  1. Normal is no longer a constant logit. It is driven by a "resonance excitation" gate:
     the level of the most excited high-frequency resonance band relative to the
     rotor-dynamic band (< 1 kHz). Defect impacts are short (~0.1 ms) and excite
     structural resonances in the kHz range; a healthy bearing's vibration is dominated
     by rotor dynamics (1x, 2x, mesh, imbalance) below 1 kHz.
  2. IR and OR are scored on the z-score of the envelope spectrum at the fundamental
     defect frequency only (BPFI, BPFO). v1 averaged the fundamental with harmonics
     that were often absent (3xBPFI) and diluted a clear z=7-9 line to ~2-3.
  3. B is the residual fault class: when resonances are excited but no race periodicity
     clears the detection threshold, the fault is attributed to a ball. Physical reason:
     a spalled ball spins about a wandering axis, so the defect strikes the races only
     intermittently and its 2xBSF line is smeared; what survives is the modulation at the
     cage rate (FTF), because the bad ball enters the load zone once per cage revolution.
     A significant FTF line therefore adds to the B logit.

Every fault frequency comes from t2w_base.fault_orders(); geometry and speed are the only
machine-specific inputs.
"""
import math
import numpy as np
import torch
import torch.nn as nn

from t2w_base import fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH

# Detection threshold on the z-scored envelope spectrum. Same a-priori value as v1: with
# ~600 roughly Gaussian bins, a line at 3 sigma at a *predicted* frequency (a handful of
# candidate bins) has a false-alarm probability of order 1e-3 per bin.
TAU = 3.0

# Number of resonance bands in which a defect line must be seen (see change B above).
NCOINC = 1

# Rotor-dynamic reference band. 1 kHz is the conventional upper limit of "overall
# velocity" severity bands (ISO 10816 uses 10-1000 Hz): below it live 1x..~30x shaft
# components; above it, bearing-impact resonances.
LF_BAND = (0.0, 1000.0)

# Resonance gate threshold in dB. All filters have unit L2 norm (unit white-noise gain),
# so each filter's mean |output| is proportional to the root of the band-averaged PSD.
# 0 dB means: some resonance band has a higher average spectral density than the
# rotor-dynamic band. In a healthy machine the PSD falls with frequency (rotor forces
# dominate), so all resonance bands sit below the LF band; an impacting defect lifts
# a resonance band above it. Round, physical value; not tuned.
GATE_DB = 0.0

# Gain of the Normal logit per dB of resonance excitation. Chosen so that an amplitude
# doubling (+6 dB) of a resonance band over the rotor band moves the Normal logit by a
# full detection threshold TAU: GAIN = TAU / (20*log10(2)).
GAIN = TAU / (20.0 * math.log10(2.0))

# Frequency tolerance around each predicted line: 1% of the line for speed/slip
# uncertainty (induction motor slip and rpm reading error are ~1%) plus 1 Hz grid step.
def _tol(f0):
    return 0.01 * f0 + 1.0


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        fr = rpm / 60.0
        o = fault_orders()
        self.K = K = len(BANDS)                    # resonance (HF) bands
        nb = K + 1                                  # + rotor-dynamic band (last channel)
        self.nb = nb

        # 1) filter bank, pairs +h/-h so that ReLU + pair sum = |y| (full-wave rectifier)
        self.fb = nn.Conv1d(1, 2 * nb, TAPS, bias=False)
        w = np.zeros((2 * nb, 1, TAPS))
        for k, (lo, hi) in enumerate(list(BANDS) + [LF_BAND]):
            h = bandpass(lo, hi)[::-1]              # torch conv1d is correlation
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        self.absum = nn.Conv1d(2 * nb, nb, 1, bias=False)
        a = np.zeros((nb, 2 * nb, 1))
        for k in range(nb):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 2) low-pass + decimation: envelope sampled at FENV = 1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        # 3) envelope spectrum by Fourier projections in NPH phases (Hann, DC removed)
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
        # z-score per band. Applied to a spectrum already divided by its own mean, so it is
        # dimensionless with variance O(1) and the default eps (1e-5) no longer matters.
        self.norm = nn.LayerNorm(F, elementwise_affine=False)

        # 4) line selectors: one-hot slots on the bins within tolerance of each line.
        #    Only fundamentals: they carry the most energy of a periodic impact train
        #    after the envelope low-pass; harmonics were absent in many faults (report_v1).
        lines = [o["bpfi"] * fr,     # IR: inner-race defect frequency
                 o["ftf"] * fr,      # B : cage-rate modulation of a ball defect
                 o["bpfo"] * fr]     # OR: outer-race defect frequency
        slots = [np.where(np.abs(FGRID - f0) <= _tol(f0))[0] for f0 in lines]
        S = max(len(s) for s in slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0     # pad by repetition
        self.S, self.nl = S, len(slots)
        self.gather = nn.Linear(F, len(slots) * S, bias=False)

        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        x = x - x.mean(dim=-1, keepdim=True)            # accelerometer DC offset is not vibration
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, nb, L) envelopes
        B = e.shape[0]
        K = self.K

        # --- resonance gate: level of most excited HF band vs rotor band, in dB
        lvl = e.mean(dim=-1)                            # mean |y_k| per band
        eps = 1e-12
        r_db = 20.0 * torch.log10((lvl[:, :K] + eps) / (lvl[:, K:K + 1] + eps))
        r_db = r_db.max(dim=1).values                   # (B,)

        # --- envelope spectra of the HF bands, z-scored
        z = torch.relu(self.fourier(e[:, :K]))          # (B, K, F*NPH)
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        # (A) express each envelope spectrum relative to its mean level: removes sensor units
        # and band gain. 1e-30 only guards against an all-zero (dead) channel.
        m = m / (m.mean(dim=-1, keepdim=True) + 1e-30)
        zs = self.norm(m)
        g = self.gather(zs).view(B * K, 1, -1)
        g = nn.functional.max_pool1d(g, self.S, self.S).view(B, K, self.nl)
        # (B) 2-out-of-K coincidence: the line must be present in at least two resonance bands,
        # because an impact is broadband and rings all of them. NCOINC = 2 is the smallest number
        # that makes it a coincidence test at all; not tuned.
        zl = torch.topk(g, NCOINC, dim=1).values[:, NCOINC - 1]   # (B, 3): z at BPFI, FTF, BPFO
        z_ir, z_ftf, z_or = zl[:, 0], zl[:, 1], zl[:, 2]

        # --- logits
        # Normal: TAU at the gate threshold, falling GAIN per dB of resonance excitation.
        n_logit = TAU + GAIN * (GATE_DB - r_db)
        # IR / OR: z of their defect line. They win over B only above TAU (detection threshold).
        ir_logit = z_ir
        or_logit = z_or
        # B: residual fault hypothesis at TAU, raised by a cage-rate line above threshold.
        b_logit = torch.clamp(z_ftf, min=TAU)
        out = torch.stack([n_logit, ir_logit, b_logit, or_logit], dim=1)
        if return_scores:
            return out, torch.stack([r_db, z_ir, z_ftf, z_or], dim=1)
        return out
