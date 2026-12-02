"""iter1: v1 + outer-race (OR) detector. See REASONING_iter1.md."""
import numpy as np, torch, torch.nn as nn
from t2w_base import *
from t2w_base import fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU
NC = 3  # fault classes with a template: IR, B, OR


def templates():
    """Harmonic templates (multiples of shaft speed), all from fault_orders()."""
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        # OR: outer-race rolling-element passes hit a stationary load zone -> pure BPFO lines
        # with no shaft sidebands. Fundamental (weight 1) plus 2nd harmonic (weight 0.5, harmonics
        # are weaker/less constant than the fundamental). Same weighted-mean-of-z form as IR/B so
        # the score is on the same scale and the same TAU=3 threshold applies.
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) banco de filtros: canal 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # conv1d de torch es correlación
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) suma de pares -> |y|
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) paso bajo y diezmado
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) Fourier en NPH fases con ventana de Hann, sin componente continua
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
        # 5) selección de bins: para cada (clase, armónico) S ranuras one-hot
        tpl = templates()
        slots, harm_w = [], []
        for c in ['IR', 'B', 'OR']:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                idx = np.where(np.abs(FGRID - f0) <= tol)[0]
                slots.append(idx)
                hw.append(wt)
            harm_w.append(np.array(hw) / np.sum(hw))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # rellena repitiendo
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        H = np.zeros((NC, len(slots)))
        s = 0
        for c, hw in zip(range(NC), harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), NC, bias=False)
        # 6) logits: Normal = constante TAU
        self.head = nn.Linear(NC, 4)
        Wh = np.zeros((4, NC)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(NC):
            Wh[c + 1, c] = 1.0
        with torch.no_grad():
            for m, v in [(self.fb, w), (self.absum, a), (self.fourier, P), (self.gather, G),
                         (self.harm, H), (self.head, Wh)]:
                m.weight.copy_(torch.tensor(v, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(bh, dtype=torch.float32))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, return_scores=False):          # x: (B, 1, WIN)
        y = torch.relu(self.fb(x))
        e = self.pool(self.absum(y))                    # (B, K, L)
        z = torch.relu(self.fourier(e))                 # (B, K, F*NPH)
        B, K, _ = z.shape
        m = z.view(B * K, 1, -1)
        m = nn.functional.max_pool1d(m, NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score por banda
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # mejor banda (MaxPool sobre K)
        out = self.head(sc)
        return (out, sc) if return_scores else out


