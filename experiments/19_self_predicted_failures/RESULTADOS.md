# Experimento 19: ¿predicen las redes escritas por un LLM sus propios fallos? — resultados (8 dic 2026)

Orden de los hechos (git lo prueba):
1. protocolo (`d0b78e5`);
2. predicciones de los tres predictores ciegos (`b8c9ac9`);
3. solo después se calculó la verdad (`truth.json`).

30 redes × 6 máquinas × resultados aplicables = 1020 casillas; 840 en las máquinas nuevas (T2-T6), con un 31 % de
fallos reales.

## Hipótesis fijadas (T2-T6, AUC sobre todas las casillas, IC 95 % remuestreando redes)
| Predictor | AUC | IC 95 % | Brier |
|---|---|---|---|
| **A, con el manual de su autor** | **0,864** | 0,823-0,898 | 0,153 |
| B, con el manual de otra red | 0,829 | 0,811-0,847 | 0,167 |
| C, sin manual (solo la tarea) | 0,830 | 0,806-0,851 | 0,191 |

- **G1** AUC(A) > 0,5: **sí**.
- **G2** A − C = +0,034 [0,003; 0,067]: **sí, por poco**.
- **G3** A − B = +0,035 [0,000; 0,064]: **sí, en el límite**.

En T1 (CWRU) el patrón es el mismo y más marcado: A 0,929, B 0,865, C 0,856, aunque los IC de las diferencias tocan 0.

## Cómo leerlo
- Casi todo el poder predictivo viene de saber **qué máquina es y qué tipo de fallo** (C ya llega a 0,83): las
  máquinas difíciles fallan con casi todas las redes.
- El manual del autor añade algo real pero pequeño sobre eso (+0,03 de AUC).

## Análisis exploratorio (no fijado de antemano)
La pregunta más fina es si el manual dice **qué red** fallará en una máquina y un tipo de fallo dados. Para eso se
calcula el AUC dentro de cada combinación máquina × resultado: 14 combinaciones con fallos y aciertos.

| | AUC medio dentro de cada máquina × resultado |
|---|---|
| A, manual propio | **0,748** |
| B, manual de otra red | 0,445 (peor que el azar) |
| C, sin manual | 0,653 |

- A − B = +0,29 [0,18; 0,45]: el manual de cada red es específico de esa red.
- A − C = +0,09 [−0,10; 0,23]: no significativo.

Lo leemos como un indicio a confirmar, no como resultado.

## Límites
- Predictores y autores son el mismo modelo (Claude Opus 5.5).
- 30 redes de dos tareas.
- Los umbrales de los resultados binarios están fijados en el protocolo, pero son una elección.
- El análisis por máquina × resultado es posterior.
