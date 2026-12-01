# Experimento 06: bucle automático, 5 sorteos y cuatro máquinas de destino

Protocolo: [`PROTOCOL.md`](PROTOCOL.md), subido antes de lanzar ningún agente y antes de descargar las máquinas nuevas
(commit `926f87f`). Incidencias y reglas añadidas, todas antes de ver los resultados a los que afectan, en el propio
protocolo. Resultados completos: [`results.json`](results.json). Ejecuciones de los agentes: [`runs/`](runs).

## El bucle
Cada iteración la hizo un agente nuevo de Claude Opus 5.5 con el prompt fijo de [`PROMPT.md`](PROMPT.md), sin memoria de las
anteriores. El arnés generó los informes, comprobó las reglas por código y ejecutó cada red sobre los 20 casos.

| Sorteo | Iteración 1 (20 casos) | Iteración 2 | Red final |
|---|---|---|---|
| 1 | 0,90 | 1,00 | iter2 |
| 2 | 0,95 | se detiene (`STOP.md`) | iter1 |
| 3 | 1,00 | 1,00 (sube el umbral de alarma) | iter2 |
| 4 | 0,90 | se detiene | iter1 |
| 5 | 0,85 | se detiene | iter1 |

Ningún fichero fue rechazado por el comprobador de reglas. Cada iteración tardó entre 1,5 y 6 minutos.
Las cinco redes son distintas entre sí: cada agente encontró su propia forma de detectar la avería de bola
(relación entre bandas, curtosis, nivel de energía, resonancia, exclusión); a cada uno se le pidió no mirar fuera de su sandbox.

## Resultados (exactitud equilibrada; media ± desviación entre los 5 sorteos; azar 25 %)

| Máquina | LLM, bucle automático | LLM v1 (sin datos) | Mejor gradiente con los mismos 20 casos | Hipótesis |
|---|---|---|---|---|
| T1. CWRU prueba 2 (misma máquina, 12 kHz) | 74,1 ± 6,8 % | 59,4 % | 83,1 ± 3,5 % (red escrita + ajuste) | H2 **no** |
| T2. HAUST-LDV (ago 2026) | **91,8 ± 9,5 %** (con línea base) | **93,9 %** | 77,5 ± 1,8 % (red escrita + ajuste) | H1 **sí**, H3 **sí** |
| T3. HS Aalen, SKF 6314 (oct 2026) | 53,3 ± 16,1 % (con línea base) | 39,8 % | 49,5 ± 5,5 % (CNN con línea base) | H1 sí (por poco), H3 **no** |
| T4. WUST, rodillos (nov 2026) | 36,5 ± 1,6 % (con línea base) | 32,7 % | 35,0 ± 0,9 % (red escrita + ajuste) | H1 sí (irrelevante: todo cerca del azar), H3 **no** |

Por sorteo, falsas alarmas y desglose por clase: `results.json`. Fallos registrados por la regla común: la red del sorteo 4
da logits no finitos con la geometría de HS Aalen (todas sus ventanas) y en WUST a 300 rpm; la del sorteo 1 no se construye
en WUST a 300 y 450 rpm. En esos casos cuentan como "sin alarma". En T3 la regla no cambió ninguna cifra respecto a la
ejecución que se cortó por falta de memoria (`results_run2_partial_T1-T3.json`).

## Qué muestra, sin adornos
1. **En la misma máquina, el gradiente gana al bucle automático.** Con los mismos 20 casos, la red escrita + ajuste por gradiente
   saca 83,1 % y el bucle 74,1 %. La edición manual del exp. 04 (85,5 %) fue mejor que cualquiera de las cinco automáticas
   (61,0-80,0 %). El sorteo 3 marcó como averiadas todas las ventanas sanas de la prueba (otra frecuencia de muestreo).
2. **En HAUST-LDV se confirma la transferencia con 5 sorteos.** Cuatro de las cinco redes del bucle sacan 95,5-97,7 % con
   1-13 % de falsas alarmas, mejor que v1; el ajuste por gradiente se queda en 75-80 % con 78-98 % de falsas alarmas.
   La red del sorteo 1 falla (marca todas las sanas): 72,9 %.
3. **En HS Aalen nadie funciona bien.** La mejor red es la del sorteo 5 (80,2 %, sin falsas alarmas); la del sorteo 4 se rompe
   con esa geometría. Todos los métodos por gradiente y v1 dan alarma en casi todas las ventanas sanas.
   La geometría es la nominal de catálogo y el rodamiento está bajo cargas de caja reductora: puede que la física supuesta no encaje.
4. **En WUST todo queda cerca del azar.** Rodamientos de rodillos a 300-1200 rpm con ventanas de 0,5 s (de 2,5 a 10 vueltas del
   eje): ningún método, con o sin LLM, distingue las averías.
5. **Lo escrito por el LLM nunca queda por debajo del gradiente en una máquina nueva**, pero solo le saca ventaja clara donde la
   física supuesta encaja (HAUST-LDV). La afirmación "lo que escribe el LLM se transfiere" vale para una de tres máquinas nuevas.
