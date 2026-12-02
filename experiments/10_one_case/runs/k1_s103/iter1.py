"""iter1: v1 (HandNet) + rama de impulsividad (curtosis por banda) para fallos de bola.

Física:
  * Un defecto en una bola golpea alternativamente pista interior y exterior (2xBSF),
    pero la bola gira sobre un eje que cambia (spin no constante), entra y sale de la
    zona de carga con la jaula (modulación a FTF) y el defecto no siempre está en
    contacto. Resultado: impactos REALES (señal impulsiva, curtosis >> 3) pero poco
    periódicos -> líneas débiles en el espectro de envolvente. v1 solo mira líneas,
    por eso no ve las bolas.
  * Un fallo de pista (IR/OR) también es impulsivo, pero sus impactos son periódicos y
    producen líneas fuertes en BPFI/BPFO, que v1 ya detecta (score >= TAU).
  * Diagnóstico por exclusión (práctica estándar): impulsivo + sin periodicidad de pista
    clara  =>  bola. Si v1 ya ve claramente IR u OR, se respeta su decisión.

Todas las frecuencias de fallo vienen de t2w_base.fault_orders() a través de HandNet
(templates()). Esta rama no usa frecuencias: solo la forma de onda de cada banda, por
lo que se traslada sin cambios a otra geometría/velocidad.
"""
import torch
import torch.nn as nn
from t2w_base import HandNet, fault_orders, TAU, BANDS  # noqa: F401  (fault_orders: fuente de las frecuencias de v1)

# Curtosis de una señal gaussiana = 3 (ruido de banda ancha de una máquina sana).
# Tonos puros (engranes, armónicos del eje) la bajan hacia 1.5, nunca la suben.
GAUSS_KURT = 3.0
# Umbral de exceso de curtosis para declarar "impulsivo".
# Estimador de curtosis con N_eff ~ 2*B*T muestras independientes (B>=2 kHz, T=0.5 s
# -> N_eff >= 2000): desviación típica ~ sqrt(24/N_eff) ~ 0.11. Un exceso de 1.5 está
# a >10 sigmas del ruido gaussiano y coincide con el criterio habitual de curtosis
# espectral (Antoni) para impactos repetidos (exceso ~1 o más). Elegido por inspección
# con margen: las ventanas sanas observadas tienen exceso <= 0.6 en todas las bandas.
K_EXC0 = 1.5
# Ancho de la rampa: con exceso = K_EXC0 + K_RAMP la evidencia satura a 1. Un tren de
# impactos con ciclo de trabajo d tiene curtosis ~ 3/d; exceso 3 (curtosis 6, d~0.5)
# es ya impulsividad inequívoca -> rampa de 1.5.
K_RAMP = 1.5
# Logit de bola por impulsividad: va de TAU - B_GAIN (sin evidencia) a TAU + B_GAIN
# (evidencia saturada) y cruza Normal a mitad de rampa (exceso = K_EXC0 + K_RAMP/2 =
# 2.25, curtosis ~5). B_GAIN < 1 unidad de z: la impulsividad sola nunca debe ganar a
# una línea de pista que v1 haya visto con z >= TAU.
B_GAIN = 0.5
# Zona de exclusión: si el score de pista (IR u OR) de v1 supera TAU - RACE_MARGIN,
# hay periodicidad de pista apreciable y la impulsividad se atribuye a la pista.
# RACE_MARGIN = B_GAIN: el logit de bola empieza a caer justo donde podría competir
# con una pista casi detectada.
RACE_MARGIN = 0.5
# Pendiente de la penalización: 2 unidades de logit por unidad de z de pista; con
# evidencia saturada (b_imp = TAU + B_GAIN) la bola cae por debajo de Normal cuando la
# pista llega a TAU - RACE_MARGIN + B_GAIN / RACE_PEN = TAU - 0.25, y por debajo de la propia pista
# antes de que esta alcance TAU, así que toda detección de pista de v1 se conserva.
RACE_PEN = 2.0


class Net(nn.Module):
    def __init__(self, rpm):
        super().__init__()
        self.base = HandNet(rpm)          # pesos v1 intactos (física de envolvente)
        self.K = len(BANDS)
        for p in self.parameters():
            p.requires_grad_(False)

    def impulsiveness(self, x):
        """Exceso de curtosis máximo sobre las bandas del banco de filtros de v1."""
        y = torch.relu(self.base.fb(x))                    # (B, 2K, T): +h, -h rectificados
        yb = y[:, 0::2] - y[:, 1::2]                       # señal pasa-banda con signo
        yb = yb - yb.mean(dim=-1, keepdim=True)
        m2 = (yb ** 2).mean(dim=-1)
        m4 = (yb ** 4).mean(dim=-1)
        kurt = m4 / (m2 ** 2 + 1e-20)                      # (B, K), = 3 si gaussiano
        return (kurt - GAUSS_KURT).max(dim=1).values       # banda más impulsiva

    def forward(self, x, return_scores=False):
        out, sc = self.base(x, return_scores=True)         # sc: (B, 3) = IR, B, OR
        kex = self.impulsiveness(x)
        imp = torch.clamp((kex - K_EXC0) / K_RAMP, 0.0, 1.0)
        race = torch.maximum(sc[:, 0], sc[:, 2])
        b_imp = (TAU - B_GAIN) + 2 * B_GAIN * imp \
            - RACE_PEN * torch.relu(race - (TAU - RACE_MARGIN))
        # Sin impulsividad (imp=0) b_imp = TAU - B_GAIN < Normal: no crea falsas alarmas.
        b_logit = torch.maximum(out[:, 2], b_imp)
        out = torch.cat([out[:, :2], b_logit[:, None], out[:, 3:]], dim=1)
        return (out, torch.cat([sc, kex[:, None]], 1)) if return_scores else out
