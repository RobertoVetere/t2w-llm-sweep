# Experimento 16: resultados parciales (8 dic 2026)

**Parcial:** 7 de los 10 agentes de C1 (semillas 161, 163-167, 170). Los otros 3 de C1 y 8 de los 10 de C0 se
cortaron por el límite de uso de la cuenta y se completarán uno a uno; C0 (H3) aún no tiene datos. Solo iteración 1.
Datos completos en `results.json` y `analysis.json`; agentes en `runs/`.

**Los 7 agentes identificaron solos que a la red le faltaban los detectores de pista** y repusieron las dos (nadie les
pidió la exterior). Ninguno recibió pista de qué faltaba.

| Exactitud equilibrada (%) | CWRU, prueba limpia | Media de 5 máquinas nuevas (alarma calibrada) |
|---|---|---|
| v0 desplegada (sin plantillas de pista) | 25,5 | 31,4 |
| v1 completa (física de libro original) | 59,4 | 49,5 |
| **LLM sin anuncio (Opus 5.5, C1)** | **65,6** | **66,9** |
| Gradiente anclado (por defecto / mejor mirando la prueba) | 31,9 / 47,4 | 31,2 / 33,9 |
| Regla de curtosis | 44,1 | 37,7 |
| Parche de prototipo | 47,8 | 35,0 |
| CNN | 44,2 | 43,4 |

Por máquina, LLM frente a v1 completa: HAUST 95,2 / 78,4 · Aalen 71,6 / 56,5 · WUST 34,0 / 32,7 · SUT-STEL 70,7 / 47,5 ·
MCC5 63,1 / 32,6.

| Hipótesis | Resultado (IC 95 %) | |
|---|---|---|
| H1 pista interior +20 en CWRU | +77,4 [75,8; 79,2] | Sí |
| H2 Normal y bola no bajan más de 5 | 0,0 [0,0; 0,1] | Sí |
| H3 C1 supera a C0 | pendiente (C0 sin terminar) | — |
| H4 gana a cada rival en CWRU | +17,8 a +33,7, 7/7 sorteos | Sí |
| H5 gana a cada rival en máquinas nuevas | +23,5 a +35,7, 7/7 sorteos | Sí |

Descriptivo: frente a v1 completa, +6,2 [5,2; 6,9] en CWRU y +17,4 [15,7; 18,8] en máquinas nuevas, 7/7 sorteos.
