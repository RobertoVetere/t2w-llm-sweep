# Experimento 11: resultados

Protocolo en [PROTOCOL.md](PROTOCOL.md). Cada método recibe **una ventana de la avería nueva que la red desplegada no
detecta + 5 ventanas sanas**, y nada más. Tres averías nuevas (pista interior IR, pista exterior OR, bola B), dos LLM
(Claude Opus 5.5 y Claude Sonnet 5.5), 5 sorteos por avería: 30 redes, 25 escritas en este experimento (B con Opus son
las del exp. 10). Exactitud equilibrada (azar 25 %), media de los 5 sorteos. T1 sin calibrar; T2-T6 con la regla de
alarma del exp. 09. Los intervalos son IC 95 % por remuestreo de sorteos, pareados (mismos casos para el LLM y el rival).
Análisis completo: [`analysis.json`](analysis.json) (`python3 analyze_11.py`).

## Resumen: ¿se cumplen las hipótesis?

| Avería nueva · LLM | H1 sube la clase nueva ≥ 20 | H2 no rompe las otras (≤ 5) | H3 gana a cada rival en T1 | H4 gana a cada rival en T2-T6 |
|---|---|---|---|---|
| IR · Opus | **Sí** (+76,6) | **Sí** (0,0) | **Sí**, a los 4 | **Sí**, a los 4 |
| IR · Sonnet | **Sí** (+77,3) | **Sí** (0,0) | **Sí**, a los 4 | **Sí**, a los 4 |
| OR · Opus | **Sí** (+85,7) | **Sí** (0,1) | **Sí**, a los 4 | **Sí**, a los 4 |
| OR · Sonnet | **Sí** (+85,6) | **Sí** (0,0) | **Sí**, a los 4 | **Sí**, a los 4 |
| B · Opus | **Sí** (+39,8) | **Sí** (0,5) | No: al prototipo, +4,4 [−0,4, 9,3] | **Sí**, a los 4 |
| B · Sonnet | **Sí** (+52,3) | **No** (17,3) | No: a ninguno | **Sí**, a los 4 |

Rivales: gradiente anclado (configuración por defecto), regla de curtosis de libro, parche de prototipo y CNN. 19 de 24
contrastes en T1 y 24 de 24 en las máquinas nuevas salen a favor del LLM con el intervalo por encima de 0.

## T1: CWRU, prueba limpia (exactitud equilibrada, %)

| Avería nueva | Red desplegada | **LLM Opus** | **LLM Sonnet** | Gradiente anclado | Gradiente anclado, mejor mirando la prueba | Curtosis | Prototipo | CNN |
|---|---|---|---|---|---|---|---|---|
| IR | 46,7 | **65,9** | **66,0** | 39,4 | 51,0 | 51,1 | 57,2 | 46,5 |
| OR | 38,1 | **59,5** | **59,5** | 31,1 | 55,3 | 47,1 | 50,0 | 42,9 |
| B | 59,4 | **68,9** | 59,5 | 45,5 | 54,4 | 49,1 | 64,5 | 46,8 |

## T2-T6: cinco máquinas nuevas, con la regla de alarma (exactitud equilibrada, %)

| Avería nueva · LLM | Red desplegada | **LLM** | Gradiente anclado | Gradiente anclado, mejor mirando la prueba | Curtosis | Prototipo | CNN |
|---|---|---|---|---|---|---|---|
| IR · Opus | 45,6 | **66,8** | 45,4 | 48,9 | 41,3 | 47,2 | 43,2 |
| IR · Sonnet | 45,6 | **65,5** | 45,4 | 48,9 | 41,3 | 47,2 | 43,2 |
| OR · Opus | 42,9 | **59,3** | 36,6 | 39,7 | 37,5 | 43,0 | 41,5 |
| OR · Sonnet | 42,9 | **59,6** | 36,6 | 39,7 | 37,5 | 43,0 | 41,5 |
| B · Opus | 49,5 | **57,7** | 51,1 | 51,3 | 34,4 | 48,0 | 31,8 |
| B · Sonnet | 49,5 | **57,5** | 51,1 | 51,3 | 34,4 | 48,0 | 31,8 |

Por máquina, LLM (Opus / Sonnet) frente al mejor rival de esa fila:

| Avería | T2 HAUST-LDV | T3 HS Aalen | T4 WUST | T5 SUT-STEL | T6 MCC5-THU (no limpia) |
|---|---|---|---|---|---|
| IR | **96,7 / 93,4** · 67,6 | **72,7 / 71,8** · 61,0 | 33,7 / 33,5 · 34,1 | **70,6 / 69,5** · 53,1 | **60,0 / 59,0** · 39,5 |
| OR | **97,4 / 96,8** · 85,0 | 58,4 / 60,1 · 63,4 | **32,5 / 33,2** · 30,4 | **54,9 / 54,4** · 42,4 | **53,5 / 53,3** · 36,9 |
| B | 95,8 / **97,9** · 96,2 | **59,2 / 59,5** · 53,4 | 33,4 / 33,5 · 33,9 | **51,4 / 52,0** · 47,2 | **48,9 / 44,5** · 33,0 |

## Qué significa

**El resultado del exp. 10 no era cosa de las bolas ni de un LLM.** Con pista interior y pista exterior pasa lo mismo, y
más claro: el LLM sube la clase nueva entre 77 y 86 puntos sin tocar las demás, y gana a los cuatro rivales en CWRU y en
las máquinas nuevas, también al gradiente anclado con la mejor configuración elegida mirando la prueba (en IR +15 en T1 y
+17 a +18 en las máquinas nuevas; en OR +4 y +20). Sonnet 5.5 da prácticamente los mismos números que Opus 5.5.

**Las averías de pista son el caso fácil para este método.** Para una pista hay una frecuencia de avería conocida y una
línea en el espectro de envolvente que se puede escribir directamente; los agentes repusieron el detector que faltaba
desde la física, y el único caso servía para comprobarlo. La bola es el caso difícil (no deja una línea limpia), y ahí el
resultado es más débil: con Opus gana a todos en las máquinas nuevas, pero en CWRU no se separa del prototipo.

**El gradiente anclado no cambia nada hasta que aprende, pero al aprender de un caso también rompe.** En CWRU apenas
aprende la clase de pista nueva (5 y 4 %) y desgasta las que la red tenía: la pista exterior cae del 85 al 53 % en la tarea
IR, y la pista interior del 51 al 20 % en la tarea OR. En la tarea B aprende la bola igual que el LLM (42 %), pero baja la
pista interior al 10 % y la exterior al 30 %; el LLM añade lo mismo y deja lo demás donde estaba. En las máquinas nuevas
queda cerca de la red desplegada. En la tarea B con la regla de alarma es el rival más duro (96,2 % en HAUST-LDV, por encima
de Opus), pero en la media de las cinco máquinas el LLM le saca 6 puntos con el intervalo por encima de 0. Elegir su
configuración mirando la prueba apenas cambia eso.

**La regla de curtosis de libro no explica lo que hacen los agentes.** Queda entre los rivales más flojos (34-41 % de media
en las máquinas nuevas): los agentes no se limitan a reinventarla.

**Un fallo grave de Sonnet.** En la tarea B, uno de los cinco agentes de Sonnet (sorteo 102) escribió una red que lo llama
todo "bola" en la prueba limpia (28,6 %; sana 0 %). Añadió un rasgo de "concentración de resonancia" (cociente máximo/mínimo
de potencia en las bandas por debajo de 10 kHz) con un umbral fijado entre las 5 sanas y la ventana de bola. En sus casos
funcionaba (6 de 6), y el propio agente anotó en STOP.md el riesgo de que una resonancia sana lo disparara; en la prueba
limpia, grabada a otra frecuencia de muestreo, el rasgo se dispara en todas las ventanas. Probablemente se debe a que las
bandas altas quedan vacías al remuestrear desde 12 kHz, pero no lo hemos verificado. Ese sorteo es el que hace fallar H2 y H3 a
Sonnet en B; los otros cuatro quedan entre 65,4 y 70,4 % sin romper las otras clases (como Opus). En las máquinas nuevas la
media de Sonnet en B sigue ganando a todos.

## Límites

- Dos LLM del mismo fabricante. Que den números casi idénticos dice que el resultado no depende de un modelo concreto,
  pero no que valga para cualquier LLM.
- Una sola máquina de partida (CWRU) y k = 1. Las máquinas nuevas solo se usan para evaluar, sin etiquetas.
- El aislamiento de los agentes es de buena fe: el repositorio y los datos se ocultan mientras trabajan, pero no se
  exporta el registro completo de sus herramientas.
- T6 (MCC5-THU) no es limpia respecto a la fecha de corte. Sin T6 (media de T2-T5), H4 se sigue cumpliendo en las seis
  combinaciones; en B la ventaja sobre el gradiente anclado baja de 6,7 a 2,7 puntos (Opus, IC [1,6, 4,1]) y de 6,4 a
  3,4 (Sonnet, [2,8, 4,0]).
- WUST sigue sin funcionar para nadie (todos los métodos entre 24 y 34 %).

## Incidencias
Ver PROTOCOL.md: corte de la sesión con la primera tanda de agentes en marcha (se repitieron desde cero los 15 agentes
sin terminar) y un fallo de la regla de curtosis con la geometría de WUST, corregido sin cambiar ninguna cifra. T4-T6 se
evaluaron en una segunda ejecución, en otra máquina, sin tocar ninguna red: `eval_11_T4_T6.log`. Las redes B de Opus dan
exactamente las mismas cifras que en el exp. 10, lo que confirma que la evaluación es la misma.

Reproducir: `scripts/get_data.sh`, luego `T2W_TARGETS=... python3 eval_11.py` y `python3 analyze_11.py`.
