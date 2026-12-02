"""iter2: iter1 + máscara de líneas síncronas con el eje en las ranuras OR.

Base (iter1): v1 (t2w_base.HandNet) + detector de pista exterior (OR).

Cambios respecto a v1 (todo lo demás es idéntico, incluidos IR y B):
  * se añade una plantilla OR en el espectro de envolvente: BPFO (peso 1.0) y 2xBPFO (peso 0.5);
  * el logit OR deja de ser la constante -10 y pasa a ser la puntuación OR, con la misma regla
    de decisión que IR y B (gana si supera TAU=3 y a las demás clases).
Cambio de iter2 (solo afecta a la plantilla OR; IR, B y Normal siguen idénticos a v1):
  * de cada ranura OR se quitan los bins que caen dentro del lóbulo principal de la ventana de Hann
    (+-2/T Hz) de un armónico entero del eje n*fr. BPFO es no síncrona (geometría + deslizamiento),
    mientras que una máquina sana tiene líneas síncronas fuertes (desequilibrio, desalineación,
    holguras: en las ventanas sanas se ven 2x, 4x, 8x con z de hasta ~5). Si una geometría o
    velocidad pone k*BPFO cerca de n*fr, sin la máscara esa línea sana dispararía OR.
Todas las frecuencias salen de t2w_base.fault_orders(); nada se ajusta con datos.
"""
import numpy as np
import torch, torch.nn as nn
from t2w_base import (fault_orders, bandpass, FS, WIN, TAPS, POOL, FENV, BANDS, FGRID, NPH, TAU)


def templates():
    """(clase, [(múltiplo del eje, peso)]).
    IR y B: copiados tal cual de v1 (se preserva su comportamiento).
    OR: el defecto en la pista exterior está fijo en la zona de carga, así que cada bola que pasa
    da un impacto de amplitud casi constante -> tren de impulsos a BPFO, SIN modulación por el eje
    (por eso no se usan bandas laterales a +-1x, al contrario que IR). El deslizamiento de las bolas
    (1-2 %) hace el tren cuasi-periódico: el armónico k se ensancha ~k veces y su pico pierde altura,
    de modo que la fundamental es la línea más fiable y el 2º armónico se toma con medio peso
    (misma convención de 0.5 que v1 usa para líneas secundarias). No se usan 3x+ (pierden coherencia
    y diluirían la media). 2xBPFO=7.17x no coincide con BPFI(5.42), BSF(2.36), 2xBSF(4.71) ni 4xBSF(9.43).
    """
    o = fault_orders()
    return {
        "IR": [(o["bpfi"], 1.0), (3 * o["bpfi"], 1.0), (o["bpfi"] - 1, 0.5), (o["bpfi"] + 1, 0.5)],
        "B":  [(2 * o["bsf"], 1.0), (4 * o["bsf"], 1.0), (o["bsf"], 0.5)],
        "OR": [(o["bpfo"], 1.0), (2 * o["bpfo"], 0.5)],
    }


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        K = len(BANDS)
        fr = rpm / 60.0
        self.K = K
        # 1) banco de filtros pasa-banda (igual que v1): canal 2k = +h_k, 2k+1 = -h_k
        self.fb = nn.Conv1d(1, 2 * K, TAPS, bias=False)
        w = np.zeros((2 * K, 1, TAPS))
        for k, (lo, hi) in enumerate(BANDS):
            h = bandpass(lo, hi)[::-1]           # conv1d de torch es correlación
            w[2 * k, 0] = h
            w[2 * k + 1, 0] = -h
        # 2) relu(+y)+relu(-y) = |y| (rectificación de la envolvente)
        self.absum = nn.Conv1d(2 * K, K, 1, bias=False)
        a = np.zeros((K, 2 * K, 1))
        for k in range(K):
            a[k, 2 * k, 0] = a[k, 2 * k + 1, 0] = 1.0
        # 3) paso bajo + diezmado a FENV=1500 Hz
        self.pool = nn.AvgPool1d(POOL, POOL)
        L = (WIN - TAPS + 1) // POOL
        self.L = L
        # 4) proyecciones de Fourier en NPH fases con Hann y sin DC (igual que v1)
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
        self.norm = nn.LayerNorm(F, elementwise_affine=False)   # z-score del espectro por banda
        # 5) selección de bins: tolerancia 1 % (deslizamiento de bolas) + 1 Hz (resolución 2 Hz de 0.5 s)
        tpl = templates()
        self.cls = ["IR", "B", "OR"]
        slots, harm_w = [], []
        # Máscara síncrona (solo OR): la envolvente dura T = L/FENV s y lleva ventana de Hann, cuyo lóbulo
        # principal mide +-2/T Hz (~4.0 Hz). Una línea de eje n*fr ocupa esos bins; dos líneas a menos de
        # 2/T no se separan. Se usa fr = rpm/60 tal cual (la velocidad es entrada medida de la red; las
        # líneas de eje no tienen deslizamiento, al contrario que las de bola).
        T = L / FENV
        half_lobe = 2.0 / T
        shaft = np.arange(1, int(FGRID[-1] / fr) + 2) * fr
        sync = np.min(np.abs(FGRID[:, None] - shaft[None, :]), axis=1) < half_lobe
        for c in self.cls:
            hw = []
            for mult, wt in tpl[c]:
                f0 = mult * fr
                tol = 0.01 * f0 + 1.0
                ok = np.abs(FGRID - f0) <= tol
                if c == "OR":
                    masked = ok & ~sync
                    if masked.any():
                        ok = masked
                    else:
                        # La línea k*BPFO está a menos de 2/T de un armónico del eje: con 0.5 s es
                        # físicamente indistinguible de una línea sana. Se le da peso 0 (sin
                        # renormalizar el resto): a esa velocidad el detector OR pierde sensibilidad,
                        # pero conserva la propiedad de v1 de no dar falsas alarmas.
                        wt = 0.0
                idx = np.where(ok)[0]
                slots.append(idx)
                hw.append(wt)
            # media ponderada (escala de z conservada); el divisor usa los pesos nominales de la
            # plantilla, así una línea anulada por la máscara solo puede bajar la puntuación.
            hw_nom = [wt for _, wt in tpl[c]]
            harm_w.append(np.array(hw) / np.sum(hw_nom))
        S = max(len(s) for s in slots)
        self.S, self.nh = S, len(slots)
        G = np.zeros((len(slots) * S, F))
        for s, idx in enumerate(slots):
            for q in range(S):
                G[s * S + q, idx[min(q, len(idx) - 1)]] = 1.0   # rellena repitiendo
        self.gather = nn.Linear(F, len(slots) * S, bias=False)
        self.slotmax = nn.MaxPool1d(S, S)
        nc = len(self.cls)
        H = np.zeros((nc, len(slots)))
        s = 0
        for c, hw in enumerate(harm_w):
            H[c, s:s + len(hw)] = hw
            s += len(hw)
        self.harm = nn.Linear(len(slots), nc, bias=False)
        # 6) logits: Normal = constante TAU (z=3, umbral a priori de v1); cada avería = su puntuación.
        #    Una avería gana solo si su media ponderada de z supera 3 -> misma tasa de falsas alarmas
        #    por clase que v1; OR usa exactamente la misma regla que IR y B.
        self.head = nn.Linear(nc, 4)
        Wh = np.zeros((4, nc)); bh = np.zeros(4)
        bh[0] = TAU
        for c in range(nc):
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
        m = nn.functional.max_pool1d(z.reshape(B * K, 1, -1), NPH, NPH).view(B, K, self.F)
        zs = self.norm(m)                               # z-score por banda
        g = self.gather(zs).view(B * K, 1, -1)
        g = self.slotmax(g).view(B, K, self.nh)
        sc = self.harm(g)                               # (B, K, 3)
        sc = sc.max(dim=1).values                       # mejor banda
        out = self.head(sc)
        return (out, sc) if return_scores else out
