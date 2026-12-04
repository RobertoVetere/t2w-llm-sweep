# Exp. 15: resultados PROVISIONALES (4 dic 2026, madrugada)

Provisionales porque los 15 agentes de Opus de la iteración 2 se cortaron por el límite de uso y están pendientes de
relanzar. Se evalúa la última iteración aceptada de cada sandbox: iteración 1 para Opus; para Sonnet, iteración 2 en
dos semillas y STOP en tres. `eval15.py --provisional` -> `results15_provisional.json`. Media de 5 sorteos por tarea.

## T1: banco ferroviario del CITEF-UPM (otras sesiones, cargas y velocidades; sin calibrar)
| Tarea (un solo error de…) | Acierto en esa avería | Falsa alarma | Exactitud equilibrada | Además, sin haberlas visto |
|---|---|---|---|---|
| Red desplegada (v1) | 0 % | 0 % | 0,50 | no ve nada |
| **OR, Opus** | **100 %** | **1 %** | **0,99** | IR 100 %, combinado 93-100 %, rodillo 0-51 % |
| **IR, Opus** | **100 %** | **0 %** | **1,00** | OR 100 %, combinado 85-100 %, rodillo 0-31 % |
| **Rodillo, Opus** | 63 % | 1 % | 0,81 | IR 100 %, OR 91-100 %, combinado 88-99 % |
| Rodillo, Sonnet | 52 % | 3 % | 0,75 | IR y OR ≈ 100 % |

**Lectura:** con un solo error del taller, sea del tipo que sea, el LLM arregla la red para **todas** las averías de pista
del banco ferroviario. Diagnostica la causa común (trozos de 0,5 s y normalización inadecuados para un eje lento) y la
corrige en general. Los rodillos, cuya firma está en la frecuencia de la jaula, se arreglan a medias.

**Hipótesis en T1:**
- H1 (acierto +30 puntos): **sí** en las cuatro.
- H2 (falsa alarma ≤ 10 %): **sí** en las cuatro.
- H3 (mejor que cada rival):
  - OR: **sí**.
  - IR: **no**. El gradiente anclado y la CNN también llegan a 1,00 con esos 6 casos; la firma de IR es muy limpia.
  - Rodillo: **no**. El prototipo (0,89) y el mejor gradiente elegido mirando la prueba (0,90) quedan por encima.

## T2 (WUST) y T3 (Aalen 6314): pruebas limpias con otros rodamientos. **No se cumple**
- **T2 (WUST), con regla de alarma:** exactitud equilibrada de 0,50 a 0,63. El arreglo hecho en el banco ferroviario no
  se lleva a los rodamientos de rodillos cilíndricos de WUST (acierto en la avería del 4 % al 30 %).
- **T3 (Aalen), con regla de alarma:** de 0,50 a 0,59, peor que varios rivales. Sin calibrar, la red marca como avería todas
  las ventanas de Aalen, sanas incluidas. La v1 desplegada ya lo hacía.
- **H4: no** en ninguna tarea.

## Conclusión provisional
El servicio funciona **dentro de la máquina donde llega el error**: un caso arregla el banco ferroviario completo, en
sesiones, cargas y velocidades que no vio. **No demuestra** que ese arreglo valga para rodamientos de otras máquinas
(WUST, Aalen) sin más.
