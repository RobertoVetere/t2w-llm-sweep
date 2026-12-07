# Experimento 16: el error único sin anunciar qué falta

Congelado antes de crear ningún sandbox y antes de lanzar ningún agente (7 dic 2026).

## Por qué
Un revisor independiente (agente limpio que solo leyó el repositorio, 7 dic 2026) señaló una debilidad del exp. 11 que
comprobamos: en las tareas IR y OR **se le decía al agente qué detector faltaba**, en tres sitios:
1. el prompt: *"it has no inner-race detector: its IR logit is a constant that never wins"*;
2. la cabecera de `t2w_base.py`: *"the IR template was removed and the IR logit is a constant that never wins"*;
3. el código: un logit fijo a −10 con el comentario `# IR: sin detector, logit constante`.
Además, la plantilla de la otra pista seguía en el código, como modelo para copiar. Así, lo medido se parece más a
"reponer una plantilla señalada" que a "diagnosticar y arreglar desde un error". También pidió una ablación sin el
ejemplo, para saber si la ventana fallada aporta algo.

## Qué cambia respecto al exp. 11 (todo lo demás, igual)
- **Red desplegada v0** (`silent_v0.py`, generada por `make_silent.py` desde `01_cwru_zero_data/handnet.py`): se borran
  **las dos** plantillas de pista (IR y OR) **sin dejar rastro**: ni nota, ni comentario, ni logit constante. Los logits IR
  y OR salen de la misma cabeza que los demás y simplemente nunca superan el umbral de Normal. Solo queda la plantilla de
  bola, que no se parece a la de una pista. Diferencia con v1, entera: `diff ../01_cwru_zero_data/handnet.py silent_v0.py`.
- **Prompt**: el mismo `PROMPT.md` del exp. 11. La descripción de la red ya no dice qué falta: *"It has been in service
  for some months and has never raised a false alarm."*
- **El informe de fallos** es el mismo del exp. 11: lista todas las clases y todos los órdenes de fallo por igual.

## Condiciones (solo pista interior; Claude Opus 5.5)
- **C1, un error:** 1 ventana IR que v0 llamó Normal (con su etiqueta del taller) + 5 sanas. Semillas 161-170.
- **C0, sin ejemplo:** el mismo aviso del taller ("se encontró una avería de pista interior que v0 llamó Normal; la
  grabación no se guardó") + 5 sanas. Ninguna ventana de avería. Semillas 181-190.
- 10 sorteos por condición (el doble que en el exp. 11), como mucho 2 iteraciones, 20 agentes.
- Sonnet y Qwen no se repiten aquí: es un límite que se declara.
- Aislamiento como en el exp. 11: sandboxes en /tmp/wsp16; mientras trabajan los agentes, el repositorio y los datos se
  mueven a una ruta oculta (`hide.sh` / `unhide.sh`). De buena fe, no criptográfico.

## Rivales (exp. 11, sobre v0 y con los mismos 6 casos de C1)
Gradiente anclado (por defecto: lr 1e-2, 300 pasos, wd 1e-2; y la mejor de la rejilla de 18 elegida mirando la prueba,
sin hipótesis), regla de curtosis de libro, parche de prototipo y CNN (5 semillas). Ninguno puede usar C0 (sin ejemplo
no tienen nada que aprender); C0 se compara solo con C1.

**Referencias, en todas las tablas:** v0 y la **v1 completa** (con sus plantillas IR y OR escritas desde la física en el
exp. 01). La distancia entre el LLM y v1 completa dice cuánto del arreglo es reponer la física de libro y cuánto añade.

## Evaluación
Como en el exp. 11: T1 (CWRU, prueba limpia, sin calibrar) y T2-T6 (HAUST-LDV, HS Aalen 6314, WUST, SUT-STEL,
MCC5-THU) con la regla de alarma del exp. 09. Exactitud equilibrada de 4 clases y acierto por clase. IC del 95 % por
remuestreo de sorteos (10 000 veces): pareado entre el LLM y los rivales (mismos casos); no pareado entre C1 y C0.

## Hipótesis
- **H1 (C1).** En T1 el acierto en IR sube al menos 20 puntos sobre v0 (media de sorteos).
- **H2 (C1).** En T1 el acierto medio de Normal y bola no baja más de 5 puntos respecto a v0.
- **H3 (el ejemplo cuenta).** En T1 el acierto en IR de C1 supera al de C0, con el IC 95 % de la diferencia por encima
  de 0. Si no se cumple, se publica que la ventana fallada no aporta nada más allá de la etiqueta del taller.
- **H4 (C1).** En T1 la exactitud equilibrada supera a cada rival (gradiente anclado por defecto, curtosis, prototipo,
  CNN), con el IC 95 % de la diferencia por encima de 0.
- **H5 (C1).** Lo mismo con la media de T2-T6 y la regla de alarma.

Descriptivo, sin hipótesis: frente a v1 completa; frente al gradiente con la mejor configuración elegida mirando la
prueba; si el agente repone también la pista exterior (nadie se lo pide); y, leyendo su `REASONING_iter*.md`, si
identifica por sí mismo que a la red le falta el detector de pista interior. Comparación exploratoria con la tarea IR
del exp. 11 (con anuncio): no es un contraste limpio, porque allí la plantilla OR seguía en la red.

Se publica todo, salga lo que salga.

## Prueba rápida
Un sandbox (C1, semilla 161), una iteración, con el aislamiento activo. Si el pipeline funciona se lanza el resto; el
resultado de la prueba se incluye. La evaluación (`eval_16.py`) se guarda en git antes de evaluar ningún agente.
