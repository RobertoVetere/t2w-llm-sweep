"""Bearing network iter1 for railway axleboxes (4 s windows, 48 kHz).

Changes from v1 (see REASONING_iter1.md):
  * One envelope spectrum over the whole 4 s window (0.25 Hz resolution, 0.125 Hz grid) instead of eight 0.5 s chunks
    (2 Hz resolution): at axle speeds of 200-500 rpm the cage frequency FTF is 1.4-3.4 Hz and the line families of
    a fault are a few Hz apart, so they cannot be resolved in 0.5 s.
  * Every line is measured in fault orders (from t2w_base.fault_orders()) times the shaft rate, against the LOCAL
    noise floor around it (median of a ring of neighbouring bins), not against a z-score of the whole spectrum.
  * Lowest band starts at 2 kHz (axlebox: below that wheel/rail/track dynamics dominate the envelope).
  * Rolling-element class now also uses cage (FTF) modulation, the textbook signature of a defective roller: the
    defect is only loaded while the roller crosses the load zone, once per cage revolution. Cage modulation is also
    used to attribute a BPFO-rate line to the roller set (non-uniform roller-pass train) rather than to the outer race.

Architecture (all weights from formulas):
  Conv1d band-pass bank (+h/-h pairs) -> ReLU -> Conv1d 1x1 (pair sum = |y|) -> AvgPool1d (envelope at 3 kHz)
  -> Hann window, DC removal -> fixed DFT (|rfft|, zero-padded x2) -> per-line peak / local-median ratio
  -> log2 (evidence in bits) -> family scores per band -> max over bands -> logic head -> logits.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from t2w_base import fault_orders

FS = 48000
TAPS = 255
POOL = 16                      # envelope at 48000/16 = 3000 Hz -> Nyquist 1500 Hz covers 2*BPFI+1x at 2000 rpm
FENV = FS / POOL               # (2*8.8+1)*33.3 Hz = 620 Hz for this bearing, < 1500 Hz with room for other geometries
# Bands: bearing impacts ring the housing in the 2-22 kHz range; below 2 kHz the axlebox envelope is dominated by
# wheel/rail/track dynamics (low-frequency structural modulation that is not bearing-specific).
BANDS = [(2000, 5000), (5000, 10000), (10000, 16000), (16000, 22000)]
SLIP = 0.02                    # rolling bearings run 1-2 % below kinematic frequencies (roller slip): +/-2 % tolerance
RING = 8                       # local floor measured out to 8 tolerances on each side (wide enough for a robust
                               # median, narrow enough to follow the 1/f colouring of the envelope spectrum)
RING_MIN_HZ = 2.0              # at least +/-2 Hz (8 frequency-resolution cells of a 4 s window) of ring
# Evidence of a line = log2(peak / local median). Noise-only envelope bins are Rayleigh distributed; the max over the
# tolerance cells divided by the local median is ~2 (1 bit) for noise. A fault family must show its two lines at an
# average of > TAU bits, i.e. ~5.7x the local floor each: for Rayleigh noise P(|X| > 5.7 * median) ~ exp(-22), so
# only real periodic impacts reach it; the healthy, very impulsive axlebox windows stay below ~2 bits (track shocks
# are aperiodic and spread over all bins, which the local median absorbs).
TAU = 2.5
CLASSES = ["Normal", "IR", "B", "OR"]


def bandpass(lo, hi, n=TAPS):
    t = np.arange(n) - (n - 1) / 2
    def lp(fc):
        return 2 * fc / FS * np.sinc(2 * fc / FS * t)
    h = (lp(hi) - lp(lo)) * np.hamming(n)
    return h / np.sqrt((h ** 2).sum())


def lines():
    """Named spectral lines in shaft orders, all from the bearing geometry."""
    o = fault_orders()
    return [
        ("bpfo", o["bpfo"]), ("2bpfo", 2 * o["bpfo"]),
        ("bpfi", o["bpfi"]), ("2bpfi", 2 * o["bpfi"]), ("bpfi-1", o["bpfi"] - 1.0), ("bpfi+1", o["bpfi"] + 1.0),
        ("bsf", o["bsf"]), ("2bsf", 2 * o["bsf"]), ("4bsf", 4 * o["bsf"]),
        ("2bsf-ftf", 2 * o["bsf"] - o["ftf"]), ("2bsf+ftf", 2 * o["bsf"] + o["ftf"]),
        ("ftf", o["ftf"]), ("2ftf", 2 * o["ftf"]),
    ]


class Net(nn.Module):
    def __init__(self, rpm, n=192000):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) band-pass bank: channel 2k = +h_k, 2k+1 = -h_k  (ReLU of the pair, summed = full-wave rectification)
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 2) low-pass + decimation -> envelope at FENV
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (n - TAPS + 1) // POOL
        self.L = L
        T = L / FENV                                   # observation time (~4 s)
        self.NFFT = 2 * L                              # zero-pad x2: grid step 1/(2T) = 0.125 Hz
        df = FENV / self.NFFT
        self.register_buffer("hann", torch.tensor(np.hanning(L), dtype=torch.float32))
        # 3) per-line index sets: peak cells within the slip tolerance, ring cells for the local floor
        names, pk_idx, rg_idx = [], [], []
        for name, mult in lines():
            f0 = mult * fr
            tol = max(SLIP * f0, 1.0 / T)              # slip, but never below one resolution cell (1/T)
            W = max(RING * tol, RING_MIN_HZ)
            fgrid = np.arange(self.NFFT // 2 + 1) * df
            p = np.where(np.abs(fgrid - f0) <= tol)[0]
            r = np.where((np.abs(fgrid - f0) <= W) & (np.abs(fgrid - f0) > 2 * tol)
                         & (fgrid > 2.0 / T))[0]       # exclude the Hann main lobe of DC (2/T)
            names.append(name); pk_idx.append(p); rg_idx.append(r)
        self.names = names
        self.idx = {nm: i for i, nm in enumerate(names)}
        P = max(len(p) for p in pk_idx); R = max(len(r) for r in rg_idx)
        pk = np.zeros((len(names), P), dtype=np.int64); pm = np.zeros((len(names), P), dtype=bool)
        rg = np.zeros((len(names), R), dtype=np.int64); rm = np.zeros((len(names), R), dtype=bool)
        for i, (p, r) in enumerate(zip(pk_idx, rg_idx)):
            pk[i, :len(p)] = p; pm[i, :len(p)] = True
            rg[i, :len(r)] = r; rm[i, :len(r)] = True
        self.register_buffer("pk", torch.tensor(pk)); self.register_buffer("pm", torch.tensor(pm))
        self.register_buffer("rg", torch.tensor(rg)); self.register_buffer("rm", torch.tensor(rm))
        with torch.no_grad():
            self.fb.weight.copy_(torch.tensor(w, dtype=torch.float32))
            self.absum.weight.copy_(torch.tensor(a, dtype=torch.float32))
        for p_ in self.parameters():
            p_.requires_grad_(False)

    def line_evidence(self, x):
        """(B, K, n_lines) evidence in bits: relu(log2(peak / local median))."""
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))[..., :self.L]                       # (B, K, L) envelope
        hw = self.hann
        e = (e - (e * hw).sum(-1, keepdim=True) / hw.sum()) * hw         # Hann-weighted DC removal + window
        S = torch.fft.rfft(e, n=self.NFFT).abs()                         # envelope spectrum (fixed DFT)
        peak = S[..., self.pk].masked_fill(~self.pm, 0.0).amax(-1)       # (B, K, n_lines)
        ring = S[..., self.rg].masked_fill(~self.rm, float("nan")).nanmedian(-1).values
        return torch.relu(torch.log2(peak / (ring + 1e-12) + 1e-12))

    def scores(self, x):
        ev = self.line_evidence(x)
        g = lambda nm: ev[..., self.idx[nm]]
        mx = lambda *t: torch.stack(t, -1).amax(-1)
        # Every family = mean of its fundamental line and its best confirming line: one isolated line is not enough.
        # OR: stationary defect in the load zone -> BPFO and its harmonic, uniform amplitude.
        s_or = 0.5 * (g("bpfo") + g("2bpfo"))
        # IR: defect rotates with the shaft through the load zone -> BPFI with 2x harmonic or +/-1x sidebands.
        s_ir = 0.5 * (g("bpfi") + mx(g("2bpfi"), g("bpfi-1"), g("bpfi+1")))
        # B (spin): a roller defect strikes both races once per spin -> 2xBSF, confirmed by 4xBSF, BSF or the
        # +/-FTF sidebands (the roller is carried by the cage through the load zone).
        s_b = 0.5 * (g("2bsf") + mx(g("4bsf"), g("bsf"), g("2bsf-ftf"), g("2bsf+ftf")))
        # B (cage modulation): the defective roller is loaded only while in the load zone, once per cage turn ->
        # FTF line with its 2nd harmonic (impulsive, not sinusoidal, modulation).
        s_cage = 0.5 * (g("ftf") + g("2ftf"))
        # best band for each family (MaxPool over bands, as in v1)
        return torch.stack([s_ir, s_b, s_or, s_cage], -1).amax(1)        # (B, 4)

    def forward(self, x):
        sc = self.scores(x)
        s_ir, s_b, s_or, s_cage = sc.unbind(-1)
        B = s_ir.shape[0]
        normal = torch.full((B,), TAU, dtype=sc.dtype, device=sc.device)
        # Rolling element: either the spin family or the cage-rate modulation.
        b = torch.maximum(s_b, s_cage)
        # Outer race: a fixed defect gives impacts of constant strength (no cage modulation). Cage-rate modulation of
        # a BPFO-rate train means the roller-pass train itself is non-uniform (a damaged roller), so cage evidence is
        # subtracted from the OR evidence (unit weight: both are in bits on the same scale).
        orr = s_or - s_cage
        return torch.stack([normal, s_ir, b, orr], -1)
