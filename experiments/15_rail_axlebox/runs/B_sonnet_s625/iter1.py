"""iter1: envelope-spectrum network on the whole 4 s window (0.25 Hz resolution instead of 2 Hz per 0.5 s chunk).
All fault frequencies come from t2w_base.fault_orders(). Every weight is a formula or a stated physical argument.
Layers: band-pass FIR bank -> |.| (relu pair) -> AvgPool (envelope, 1500 Hz) -> Hann+DFT (fixed rfft) ->
amplitude/median (SNR) -> masked max at fault harmonics -> harmonic mean -> per-band max -> logits."""
import math
import numpy as np
import torch, torch.nn as nn
import t2w_base as tb
from t2w_base import fault_orders, bandpass, FS, TAPS, POOL, FENV, BANDS

TAU = 4.5     # Normal logit. Envelope line / median-of-spectrum ratio. For noise-only (Rayleigh-like) bins the max of a few
              # bins x 5 bands x 2-3 harmonics averaged stays <~4 (healthy cases here: <=3.4); a real fault line is >>5. Chosen by inspection.
TOL_REL, TOL_ABS = 0.02, 0.5   # peak search window: +-2 % of f (speed/slip uncertainty) + 0.5 Hz (~2 bins of 4 s Hann)
SB_FULL = 0.5  # sideband/line ratio at which the cage-modulation evidence is considered complete (physical: m=0.5 = 50 % AM depth)


class Net(nn.Module):
    def __init__(self, rpm, n_samples=192000):
        super().__init__()
        K = len(BANDS); self.K = K
        fr = rpm / 60.0
        o = fault_orders()
        # 1) band-pass bank (+h, -h) -> ReLU -> sum = |y|  (same physics as v1)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        w = np.zeros((2 * K, 1, TAPS)); a = np.zeros((K, 2 * K, 1))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h; w[2 * k + 1, 0] = -h
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        self.pool = nn.AvgPool1d(POOL, POOL)
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
        L = (n_samples - TAPS + 1) // POOL; self.L = L
        win = np.hanning(L)
        self.register_buffer("win", torch.tensor(win / win.sum(), dtype=torch.float32))
        self.NFFT = 2 * L                                     # zero padding x2 -> bin = FENV/NFFT ~0.125 Hz
        f = np.fft.rfftfreq(self.NFFT, 1 / FENV); df = f[1]
        # 2) harmonic masks. Each template item: (frequency in shaft orders, weight)
        def item(order):
            f0 = order * fr
            tol = TOL_REL * f0 + TOL_ABS
            return (np.abs(f - f0) <= tol).astype(np.float32)
        tpl = {
            "IR": [o["bpfi"], 2 * o["bpfi"], 3 * o["bpfi"]],       # inner race passes: BPFI and harmonics
            "B":  [o["bsf"], 2 * o["bsf"], 4 * o["bsf"]],          # roller spin, impacts on both races (2 BSF), 4 BSF
            "OR": [o["bpfo"], 2 * o["bpfo"], 3 * o["bpfo"]],       # outer race passes
        }
        masks = []
        for c in ["IR", "B", "OR"]:
            for m in tpl[c]:
                masks.append(item(m))
        # cage-rate sidebands of the BPFO line (roller fault modulated by load-zone passage at FTF)
        for s in (-1, 1):
            masks.append((np.abs(f - (o["bpfo"] + s * o["ftf"]) * fr) <= TOL_REL * o["bpfo"] * fr * 0.5 + 0.3).astype(np.float32))
        # noise reference: spectrum between 0.5 fr and (3*BPFI+1) fr (median over this range)
        ref = ((f >= 0.5 * fr) & (f <= (3 * o["bpfi"] + 1) * fr)).astype(np.float32)
        self.register_buffer("masks", torch.tensor(np.stack(masks)))          # (M, F)
        self.register_buffer("ref", torch.tensor(ref))
        self.ref_idx = torch.tensor(np.nonzero(ref)[0])
        self.nIR, self.nB, self.nOR = len(tpl["IR"]), len(tpl["B"]), len(tpl["OR"])
        # clamp for tiny-signal safety
        self.eps = 1e-12

    def forward(self, x):
        e = self.pool(self.absum(torch.relu(self.fb(x))))          # (B,K,L)
        e = e - e.mean(-1, keepdim=True)                              # remove DC
        sp = torch.fft.rfft(e * self.win, n=self.NFFT).abs()          # (B,K,F) amplitude spectrum
        med = sp[..., self.ref_idx].median(dim=-1, keepdim=True).values + self.eps
        snr = sp / med                                                # line/median
        pk = (snr.unsqueeze(-2) * self.masks).amax(-1)                # (B,K,M) peak per template item
        i0 = 0
        sc_ir = pk[..., i0:i0 + self.nIR].mean(-1); i0 += self.nIR
        sc_b = pk[..., i0:i0 + self.nB].mean(-1); i0 += self.nB
        line = pk[..., i0:i0 + self.nOR]; i0 += self.nOR
        sc_bp = line.mean(-1)                                         # BPFO train evidence
        # B/OR split of the BPFO train: a roller fault is only active in the load zone, once per cage turn, so its
        # BPFO line carries amplitude modulation at FTF (sidebands BPFO+-FTF); a fixed outer-race defect does not.
        sb = pk[..., i0:i0 + 2].amax(-1)                              # strongest cage sideband
        r = (sb / (line[..., 0] + self.eps)).clamp(0, 1)              # sideband/line ratio (AM depth/2)
        wB = 0.5 + 0.5 * (r / SB_FULL).clamp(0, 1)                    # 0.5 = undecided (a BPFO train alone cannot tell roller from outer race)
        sc_or = sc_bp * (1 - wB)
        sc_b = torch.maximum(sc_b, sc_bp * wB)
        sc = torch.stack([sc_ir, sc_b, sc_or], -1).amax(1)            # best band, (B,3)
        n = torch.full_like(sc[:, :1], TAU)
        return torch.cat([n, sc], -1)
