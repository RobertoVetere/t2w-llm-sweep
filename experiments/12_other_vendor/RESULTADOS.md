# Experimento 12, primera etapa: resultados (averías de pista)

Protocolo en [PROTOCOL.md](PROTOCOL.md). Qwen3.8-27B (abierto, Alibaba, BF16 en una H100) recibe lo mismo que Opus y
Sonnet en el exp. 11: una ventana de la avería nueva que la red desplegada no detecta y cinco sanas, el mismo prompt
palabra por palabra, la misma comprobación de reglas y como mucho dos iteraciones. Misma evaluación y mismos rivales
(sus resultados son los del exp. 11, que recibieron los mismos casos). Análisis: [`analysis.json`](analysis.json)
(`python3 analyze_12.py`). Primera etapa: averías de pista (IR, OR); la bola queda para la segunda etapa.

## ¿Se cumplen las hipótesis con Qwen?

| Avería nueva | H1 sube la clase nueva ≥ 20 | H2 no rompe las otras (≤ 5) | H3 gana a cada rival en T1 | H4 gana a cada rival en T2-T6 |
|---|---|---|---|---|
| IR | **Sí** (+77,6) | **Sí** (0,0) | **Sí**, a los 4 y al anclado elegido mirando la prueba | **Sí**, a todos |
| OR | **Sí** (+79,3) | **Sí** (0,1) | **Sí**, a los 4 y al anclado elegido mirando la prueba | **Sí**, a todos |

Todos los intervalos de confianza del 95 % quedan por encima de 0. El margen más estrecho: OR en T1 frente al gradiente
anclado con la mejor configuración elegida mirando la prueba, +2,6 [0,2, 4,9].

## Exactitud equilibrada (%), media de 5 sorteos

| Avería nueva | Red | T1 (CWRU limpia) | Media T2-T6 (regla de alarma) |
|---|---|---|---|
| IR | v1 sin ese detector | 46,7 | 45,6 |
| IR | **Qwen3.8-27B** | **66,1** | **66,2** |
| IR | Opus (exp. 11) | 65,9 | 66,8 |
| IR | Sonnet (exp. 11) | 66,0 | 65,5 |
| IR | Mejor rival | 57,2 (prototipo) | 48,9 (anclado, elegido mirando la prueba) |
| OR | v1 sin ese detector | 38,1 | 42,9 |
| OR | **Qwen3.8-27B** | **57,9** | **59,1** |
| OR | Opus (exp. 11) | 59,5 | 59,3 |
| OR | Sonnet (exp. 11) | 59,5 | 59,6 |
| OR | Mejor rival | 55,3 (anclado, elegido mirando la prueba) | 43,0 (prototipo) |

Por máquina, Qwen (IR / OR): HAUST-LDV 96,8 / 95,8 · HS Aalen 70,6 / 61,1 · WUST 33,7 / 32,8 · SUT-STEL 71,8 / 55,0 ·
MCC5-THU 58,4 / 50,7.

## Qué significa
Un modelo abierto de 27 000 millones de parámetros, de otro fabricante y en una sola GPU, repite el arreglo con un solo
error de Opus y Sonnet: recupera la clase que faltaba sin tocar las demás y gana a todos los rivales en CWRU y en las
cinco máquinas nuevas. En pista interior sus números son prácticamente los de Claude. En pista exterior, tres de los cinco
sorteos coinciden con Claude y dos detectan la pista exterior algo peor (70 % frente a 86 %), sin romper nada.

## Límites
- Primera etapa: solo averías de pista. La bola, el caso difícil también con Claude, queda para la segunda etapa.
- IR 114, OR 134 y OR 135 se evalúan con su iteración 1 (la 2 se cortó por la infraestructura; ver PROTOCOL.md). En el
  exp. 11, 12 de las 20 redes de pista de Opus y Sonnet también se quedaron en la iteración 1, por decisión del agente.
- La fecha de corte de Qwen no es pública y puede ser posterior a la publicación de las máquinas nuevas: para Qwen no
  tienen la misma garantía de no haberlas visto que para Claude.
- El entorno del agente no es el mismo: Qwen usa un arnés mínimo con las mismas capacidades, no Claude Code.
- Las incidencias de montaje (servidor, transporte, cortes de la sesión) están en PROTOCOL.md; ninguna cambió una red
  terminada.
