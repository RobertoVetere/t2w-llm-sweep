# Experimento 18: el control sin ejemplo en la avería difícil (bola)

Congelado antes de crear ningún sandbox y de lanzar ningún agente (8 dic 2026).

## Por qué
En el exp. 16 (pista interior), quitar la ventana de avería apenas cambió el arreglo: +1,6 puntos de acierto en pista
interior en CWRU (IC 0,4-3,1). La lectura propuesta es que **el caso de error actúa como señalador, no como
información**, y que los estudios de programación de pesos que dan ejemplos deberían incluir un *control sin ejemplo*.
La objeción obvia: la pista interior tiene una física de libro (BPFI) que el LLM ya conoce. La bola es el caso
contrario: no tiene una firma espectral limpia (en los exp. 10-11 fue la avería débil). Este experimento repite el
control en la bola para ver si el ejemplo importa cuando el conocimiento del dominio es pobre.

## Diseño (igual que el exp. 16 salvo lo indicado)
- **Red desplegada:** v1 del exp. 01 **sin tocar** (`01_cwru_zero_data/handnet.py`). Ya detecta muy poca bola por sí
  sola (2 % en CWRU), así que no hace falta quitar nada ni anunciar nada.
- **Prompt:** el `PROMPT.md` del exp. 11/16, con la descripción neutra *"It has been in service for some months and has
  never raised a false alarm."* (el exp. 11 decía *"detects almost no ball faults"*; aquí no).
- **C1, con ejemplo:** 1 ventana de bola que v1 no marcó como bola (con su etiqueta del taller) + 5 sanas.
  Semillas 201-205.
- **C0, sin ejemplo:** el parte del taller ("se encontró una avería de bola que v1 no marcó; la grabación no se
  guardó") + 5 sanas. Semillas 221-225.
- 5 agentes por condición, Claude Opus 5.5, una iteración, **lanzados de uno en uno**. Aislamiento como en el exp. 16.
- Rivales (solo en C1, con los mismos 6 casos): gradiente anclado por defecto, prototipo, curtosis, CNN.
- Evaluación: la del exp. 16 (`eval_18.py`, derivado de `eval_16.py`), T1 (CWRU) y T2-T6 con la regla de alarma.

## Medidas
- **Principal, D_B:** media del acierto en Normal y en bola (la tarea pedida), en T1 y en la media de T2-T6.
- Secundarias: acierto en bola; acierto en pista interior y exterior (no deben romperse); exactitud de 4 clases.

## Hipótesis y lectura fijada de antemano
- **F1 (C1).** En T1 el acierto en bola sube al menos 10 puntos sobre v1.
- **F2 (la pregunta).** Diferencia C1 − C0 en D_B en T1, con IC 95 % (remuestreo no pareado de sorteos).
  - Si el IC está por encima de 0: *el ejemplo importa cuando el conocimiento es pobre*; con el exp. 16, la frontera
    del control sin ejemplo queda delimitada.
  - Si el IC incluye 0: el ejemplo tampoco aporta en la avería difícil.
  Se publica cualquiera de las dos.
- **F3 (C0 y C1).** En T1 el acierto medio en pista interior y exterior no baja más de 5 puntos respecto a v1.

Descriptivo: lo mismo en máquinas nuevas; frente a los rivales; con 5 sorteos por condición, la potencia es baja y se
dice.
