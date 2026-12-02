# Experimento 10: resultados

Protocolo en [PROTOCOL.md](PROTOCOL.md). Cada método recibe **k ventanas de bola que v1 falló + 5 ventanas sanas**, y nada
más. 5 sorteos por k; gradiente y CNN con 5 semillas por sorteo. Exactitud equilibrada (azar 25 %), media ± desviación
entre sorteos; FA = falsas alarmas. T1 sin calibrar (como en el exp. 06); T2-T6 con la regla de alarma del exp. 09.

## Con UN solo caso (k = 1)

| Máquina | v1 | **LLM (bucle)** | Prototipo | Ajuste por gradiente | CNN |
|---|---|---|---|---|---|
| T1 CWRU, prueba limpia | 59,4 | **68,9 ± 3,6** | 64,5 ± 3,6 | 34,7 ± 6,6 | 46,8 ± 4,1 |
| T2 HAUST-LDV | 78,4 | **95,8 ± 5,3** | 78,7 | 69,3 | 36,2 |
| T3 HS Aalen | 56,5 | **59,2 ± 1,6** | 52,4 | 29,1 | 29,3 |
| T4 WUST | 32,7 | **33,4 ± 2,3** | 31,7 | 28,2 | 28,1 |
| T5 SUT-STEL | 47,5 | **51,4 ± 1,9** | 47,2 | 26,8 | 40,5 |
| T6 MCC5-THU (no limpia) | 32,6 | **48,9 ± 1,7** | 29,8 | 25,0 | 25,0 |
| Media T2-T6 | 49,5 | **57,7** | 48,0 | 35,7 | 31,8 |

**En CWRU, qué arregla y qué rompe cada uno (acierto por clase: sana / IR / bola / OR):**
- v1: 100 / 51 / 2 / 85
- **LLM: 100 / 50 / 42 / 84** → sube la bola del 2 al 42 % y deja todo lo demás igual.
- Prototipo: 94 / 15 / 99 / 50 → encuentra casi todas las bolas, pero rompe pista interior y exterior y da falsas alarmas.
- Gradiente: 100 / 0 / 36 / 3 → olvida lo que v1 sabía hacer.
- CNN: 92 / 0 / 95 / 0 → lo llama todo "bola" o "sana".

Con k = 3 el bucle queda igual (70,6 en T1; 57,3 de media en T2-T6): con tres casos no gana nada sobre uno.

## Respuestas a las hipótesis (k = 1)
- **D1. ¿El LLM sube la bola en T1 al menos 20 puntos? Sí:** del 2 % al 42 % (+40).
- **D2. ¿No empeora a v1 en T1? Sí:** 68,9 frente a 59,4; sana, IR y OR quedan igual (100/50/84 frente a 100/51/85).
- **D3. ¿Supera al gradiente en T1 por más de la desviación entre sorteos? Sí:** 68,9 frente a 34,7; diferencia 34 puntos,
  desviación 3,6.
- **D4. ¿Supera al gradiente en las máquinas nuevas, con la regla de alarma? Sí:** 57,7 frente a 35,7 de media; gana en las
  cinco, y también al prototipo y a v1 en las cinco.

## Qué significa
Con un solo error, **el LLM arregla el detector sin romperlo**, y el arreglo viaja: mejora a v1 en las seis máquinas, en
HAUST-LDV de 78,4 a 95,8 %. El gradiente con ese caso destroza lo que v1 sabía hacer (pista interior y exterior caen a casi
0). El prototipo, el método clásico de un solo ejemplo, gana al LLM en detectar bolas en CWRU, pero a costa de romper las
demás clases, y no aporta nada en las máquinas nuevas.

Por qué funciona: los diez agentes llegaron por separado a la misma idea física, que una bola dañada golpea de forma irregular
(señal impulsiva, curtosis alta) sin una línea limpia en su frecuencia, y la añadieron como un camino nuevo que solo actúa
cuando v1 dice "sana" y no ve avería de pista. Eso explica que lo que ya funcionaba no se toque.

Límites: un solo LLM y un solo tipo de avería nueva (bola), en una máquina de partida (CWRU). Las averías de bola en otras
máquinas siguen detectándose poco (2-20 %): la mejora en las máquinas nuevas viene sobre todo de que pista interior y
exterior se clasifican mejor y con menos falsas alarmas. T6 no es limpia.

Incidencia: la primera evaluación se quedó sin memoria en WUST; T4-T6 se evaluaron en una segunda ejecución (ver PROTOCOL.md).

Reproducir: `python eval_10.py` (con `T2W_TARGETS=...` para máquinas concretas; `T2W_QUICK=1` para la prueba rápida).
