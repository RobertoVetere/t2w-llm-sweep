# Experimento 16: el error único sin anunciar qué falta — resultados (8 dic 2026)

20 agentes de Claude Opus 5.5 (10 en C1, 10 en C0), una iteración cada uno. Los 20 pasaron el control de reglas.
Datos: `results.json`, `analysis.json`; sandboxes y razonamientos de cada agente en `runs/`.

## Incidencias (declaradas)
- La primera tanda se lanzó con 19 agentes en paralelo y el límite de uso de la cuenta cortó 18 de ellos a medias.
  Los 7 de C1 que habían terminado se conservaron. Los 13 cortados (3 de C1, 10 de C0) se **reiniciaron desde cero**:
  se borró todo lo que habían escrito y se relanzaron uno a uno con el mismo prompt y el mismo sandbox.
- El protocolo permitía hasta 2 iteraciones; solo se ha hecho la 1 en todos los agentes. La 2 queda para una segunda etapa.

## Lo principal
**Los 20 agentes descubrieron por sí mismos que a la red le faltaban los detectores de pista** (lo dicen en su
`REASONING_iter1.md`), sin que nada en el prompt ni en el código lo anunciara. 19 de 20 repusieron también la pista
exterior, que nadie pidió.

| Exactitud equilibrada (%) | CWRU, prueba limpia | Media de 5 máquinas nuevas (alarma calibrada) |
|---|---|---|
| v0 desplegada (sin plantillas de pista) | 25,5 | 31,4 |
| v1 completa (física de libro original, exp. 01) | 59,4 | 49,5 |
| **LLM, C1 (parte del taller + 1 ventana de avería + 5 sanas)** | **65,3** | **67,2** |
| **LLM, C0 (parte del taller + 5 sanas, sin ventana de avería)** | **62,2** | **61,7** |
| Gradiente anclado (por defecto / mejor mirando la prueba) | 33,3 / 48,0 | 32,1 / 34,7 |
| Regla de curtosis | 44,1 | 37,7 |
| Parche de prototipo | 48,1 | 35,6 |
| CNN | 43,9 | 43,3 |

Por máquina (C1 / C0 / v1 completa): HAUST 95,8 / 94,7 / 78,4 · Aalen 72,2 / 62,1 / 56,5 · WUST 34,0 / 31,5 / 32,7 ·
SUT-STEL 71,6 / 61,7 / 47,5 · MCC5 62,5 / 58,6 / 32,6.

## Hipótesis (IC 95 %, remuestreo de sorteos)
| | Resultado | |
|---|---|---|
| H1 pista interior +20 en CWRU (C1) | +76,9 [75,7; 78,4] | Sí |
| H2 Normal y bola no bajan más de 5 (C1) | 0,0 [0,0; 0,1] | Sí |
| H3 pista interior C1 > C0 en CWRU | +1,6 [0,4; 3,1] | Sí, pero pequeña |
| H4 gana a cada rival en CWRU (C1) | +17,2 a +32,0; 10/10 sorteos contra cada uno | Sí |
| H5 gana a cada rival en máquinas nuevas (C1) | +23,9 a +35,1; 10/10 sorteos contra cada uno | Sí |

Descriptivo: frente a v1 completa, C1 gana +5,9 [5,0; 6,7] en CWRU y +17,7 [16,4; 18,7] en máquinas nuevas (10/10).
Exploratorio: C1 frente a C0 en máquinas nuevas, +5,5 [1,7; 9,9].

## Cómo leerlo
1. **La objeción "se le dijo qué faltaba" no se sostiene.** Sin ningún anuncio, los 20 agentes encuentran el hueco y
   lo arreglan; el resultado (65,3 en CWRU) es el mismo que con anuncio en el exp. 11 (65,9).
2. **El arreglo no es reponer la física de libro:** supera a v1 completa en todas las máquinas, sobre todo en las
   nuevas (+17,7 puntos).
3. **La ventana de avería aporta poco a la pista interior.** H3 se cumple, pero por 1,6 puntos: sin haber visto la
   avería (C0), el agente acierta casi lo mismo (75-76 % frente a 75-81 %). Lo que repara la red es *saber qué avería
   se escapó* y razonar con la física. La ventana sí mejora el conjunto (+3 en CWRU, +5,5 en máquinas nuevas), sobre
   todo porque ayuda a escribir mejor la pista exterior y a ajustar la alarma.
   El resultado se describe mejor como **"reparar la red a partir de un parte del taller"** que como "aprender de un
   ejemplo".
4. Límites: un solo LLM (Opus), una iteración, una tarea (pista interior), y CWRU como máquina de partida.
