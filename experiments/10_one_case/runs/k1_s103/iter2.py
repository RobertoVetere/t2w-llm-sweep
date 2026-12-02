"""iter2: iter1 (v1 + rama de impulsividad para bolas) con un requisito de REPETICIÓN.

Problema de iter1: usaba la curtosis de toda la ventana de 0.5 s. Un único golpe ajeno
al rodamiento (holgura, un golpe en la carcasa, un pico eléctrico) basta para disparar
la curtosis de la ventana completa y produciría un falso "B".

Física añadida:
  * Una bola defectuosa viaja con la jaula: entra en la zona de carga una vez por
    revolución de la jaula (periodo 1/FTF). Mientras está cargada golpea las pistas
    (a 2xBSF), aunque de forma irregular porque su eje de giro cambia. Por tanto la
    impulsividad de un fallo de bola REAPARECE en la mayoría de las revoluciones de la
    jaula, aunque no produzca líneas limpias en el espectro de envolvente.
  * Un golpe aislado aparece en una sola revolución de jaula.
  => Se parte la ventana en tramos de una revolución de jaula (longitud 1/FTF, FTF de
     t2w_base.fault_orders()), se calcula el exceso de curtosis en cada tramo y se toma
     la MEDIANA sobre tramos (impulsivo en la mayoría de las revoluciones), luego el
     máximo sobre bandas. Lo demás (exclusión de pistas, logits de v1) es como iter1.

Todas las frecuencias de fallo vienen de t2w_base.fault_orders() (templates() en v1 y
FTF aquí). Ninguna se escribe a mano.
"""
import math
import torch
import torch.nn as nn
from t2w_base import HandNet, fault_orders, TAU, BANDS, FS

# Curtosis de una señal gaussiana = 3; tonos puros la bajan, solo los impactos la suben.
GAUSS_KURT = 3.0
# Al menos 3 tramos para que "mayoría" (mediana) tenga sentido: con 3 tramos un golpe
# aislado afecta como mucho a 1 y la mediana lo ignora.
MIN_SUB = 3
# Umbral de exceso de curtosis por tramo. Un tramo dura una revolución de jaula
# (~86 ms a 1750 rpm). Para la banda más estrecha (2 kHz) N_eff ~ 2*B*T ~ 340 muestras
# independientes -> desviación típica del estimador sqrt(24/N_eff) ~ 0.27; la mediana
# de 5 tramos la reduce ~ x0.55 -> ~0.15. Un exceso de 1.0 está a >6 sigmas del ruido
# gaussiano (iter1 usaba 1.5 con la ventana completa; aquí el tramo es más corto y la
# mediana es un estadístico más conservador que la media, por eso se baja el umbral).
# Por inspección: tramos de las ventanas sanas, mediana <= 0.6 en todas las bandas.
K_EXC0 = 1.0
# Rampa: la evidencia satura con exceso 2.0 (curtosis 5) en la mayoría de las
# revoluciones de jaula: un tren de impactos con ciclo de trabajo ~0.6 sostenido.
K_RAMP = 1.0
# Igual que iter1: el logit de bola va de TAU-0.5 (sin evidencia, < Normal) a TAU+0.5.
B_GAIN = 0.5
# Exclusión de pistas idéntica a iter1: si v1 ve periodicidad de pista apreciable
# (score >= TAU - 0.5) la impulsividad se atribuye a la pista y el logit de bola cae
# 2 unidades por unidad de z, por debajo de la pista antes de que esta alcance TAU.
RACE_MARGIN = 0.5
RACE_PEN = 2.0


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)          # pesos v1 intactos
        self.K = len(BANDS)
        fr = rpm / 60.0
        ftf = fault_orders()["ftf"] * fr  # frecuencia de la jaula (Hz)
        self.cage_len = int(round(FS / ftf))   # muestras por revolución de jaula
        for p in self.parameters():
            p.requires_grad_(False)

    def impulsiveness(self, x):
        """Mediana (sobre revoluciones de jaula) del exceso de curtosis; máximo por banda."""
        y = torch.relu(self.base.fb(x))                    # (B, 2K, T)
        yb = y[:, 0::2] - y[:, 1::2]                       # señal pasa-banda con signo
        T = yb.shape[-1]
        n_sub = max(MIN_SUB, T // self.cage_len)
        sl = T // n_sub
        seg = yb[..., : n_sub * sl].reshape(yb.shape[0], yb.shape[1], n_sub, sl)
        seg = seg - seg.mean(dim=-1, keepdim=True)
        m2 = (seg ** 2).mean(dim=-1)
        m4 = (seg ** 4).mean(dim=-1)
        kex = m4 / (m2 ** 2 + 1e-20) - GAUSS_KURT          # (B, K, n_sub)
        kmed = kex.median(dim=-1).values                    # impulsivo en la mayoría
        return kmed.max(dim=1).values                       # banda más impulsiva

    def forward(self, x, return_scores=False):
        out, sc = self.base(x, return_scores=True)          # sc: (B, 3) = IR, B, OR
        kex = self.impulsiveness(x)
        imp = torch.clamp((kex - K_EXC0) / K_RAMP, 0.0, 1.0)
        race = torch.maximum(sc[:, 0], sc[:, 2])
        b_imp = (TAU - B_GAIN) + 2 * B_GAIN * imp \
            - RACE_PEN * torch.relu(race - (TAU - RACE_MARGIN))
        b_logit = torch.maximum(out[:, 2], b_imp)
        out = torch.cat([out[:, :2], b_logit[:, None], out[:, 3:]], dim=1)
        return (out, torch.cat([sc, kex[:, None]], 1)) if return_scores else out
