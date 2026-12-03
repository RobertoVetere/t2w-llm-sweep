# Experimento 13, versión 3 del protocolo, parte C: el servicio de arreglo en un motor nuevo (3 dic 2026)

Escrito y subido antes de crear ningún sandbox de esta parte. Datos, remuestreo, ventanas, metadatos de máquina,
aislamiento, reglas del agente, representación z, rivales y regla de alarma: como en `PROTOCOL.md` salvo lo que se dice aquí.

## Situación (la que se preregistra, sabiendo ya lo que dice `RESULTADOS_A.md`)
La red de física `current_v1.py` se despliega en el motor WEG y falla: no detecta ninguna barra rota (ventanas de 1 s) y,
sin calibrar, da alarma de excentricidad en todos los registros. Es el caso de uso del servicio: la red se ha desplegado en
una máquina nueva, llega **un solo error confirmado** y hay que arreglarla en minutos, sin entrenar. Que v1 falla en WEG se
sabía antes de escribir esto (parte A); por eso las hipótesis se miden solo en registros que no entran en los casos.

## Casos (semillas 401-405)
Cargas del 50 y 75 %. Reserva: registros de 10 mm con número 1-10 y sanos con número 1-25 (la mitad de línea base de la
parte A). Cada sorteo: **1 arranque con la barra rota (10 mm)** y 5 sanos, todos de la reserva. Una fase, 1 s, 3200 Hz,
machine = {P: 1, rated_slip: 0.042}. El agente recibe el código completo de v1 (`t2w_base.py`), su informe sobre los 6
casos y `PROMPT_B.md` con el texto de los casos adaptado. Como mucho 2 iteraciones, STOP.md permitido. Claude Opus 5.5 y
Claude Sonnet 5.5, mismos casos por semilla: 10 sandboxes.

## Prueba
- **T3 (principal): WEG, cargas 50-75 %, registros que no están en la reserva:** sanos 26-50 y 10 mm 11-50.
  **Sin calibrar** (el servicio no debe pedir datos de la máquina nueva); con la regla del exp. 09 como secundaria
  (línea base: sanos 1-25).
- Sin hipótesis: curva de alarma frente a la profundidad (1-9 mm) y carga 0. Salvedad de los autores: sano, 1 y 2 mm son
  de otra sesión y otro montaje. Un detector que aprendiera la sesión daría la misma alarma de 3 a 10 mm; uno físico
  debería crecer con la profundidad. Se informa el Spearman entre profundidad (3-10 mm) y tasa de alarma de barra rota.
- **No romper lo que ya funcionaba:** T1 = MCC5 (1000 y 3000 rpm, sin calibrar) y T2 = LIMAN-C (cargas 60-100, con la
  regla de alarma), con los metadatos de cada máquina.

## Rivales (mismos 6 casos)
Gradiente anclado a v1 (por defecto y mejor de la rejilla mirando la prueba), regla de libro (dispara barra rota por
encima de -45 dB en (1 - 2s)f; donde dispara, BRB pasa a ser el logit mayor), parche de prototipo (exp. 10) y CNN sobre z
(5 semillas), con las definiciones de `PROTOCOL.md`. Referencia: v1 sin tocar.

## Hipótesis (para cada LLM; media de 5 sorteos; IC por remuestreo pareado de sorteos, 10 000 veces)
- **HC1.** En T3, sin calibrar, el acierto en barra rota sube al menos 30 puntos sobre v1.
- **HC2.** En T3, sin calibrar, la exactitud equilibrada sano/barra rota es al menos 0,70.
- **HC3.** En T3, sin calibrar, el LLM supera a cada rival (gradiente por defecto, regla de libro, prototipo, CNN) con el
  IC de la diferencia por encima de 0.
- **HC4.** No rompe: en T2 la exactitud equilibrada con la regla no baja más de 0,05 respecto a v1, y en T1 el acierto
  medio en barra rota, VU y SE no baja más de 10 puntos.
Se publica todo, salga lo que salga.

## Prueba rápida
Opus, semilla 401, una iteración, evaluada solo en T3 sin calibrar. Criterio para seguir: barra rota ≥ 33 % y falsa
alarma en sanos ≤ 30 %. Si no, se para y se documenta.
