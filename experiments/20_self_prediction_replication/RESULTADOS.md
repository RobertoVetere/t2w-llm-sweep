# Experimento 20: réplica — las redes escritas por un LLM predicen sus propios fallos (8 dic 2026)

Orden de los hechos, que git deja probado:
1. Protocolo (`1e11668`).
2. Predicciones de los cinco predictores a ciegas (`ee09d53`).
3. Solo después, la verdad (`truth.json`).

**Material:** 35 redes que nunca se habían usado para esto, de los exp. 11 y 12. Las escribieron tres LLM de dos fabricantes (Opus, Sonnet y Qwen3.8-27B) para tres tareas: pista interior, pista exterior y bola. En total, 1190 casillas.

## Medida principal (fijada de antemano)
AUC medio dentro de cada máquina × resultado en T2-T6, con 12 combinaciones. El IC 95 % sale de remuestrear las redes.

| Predictor | Manual propio (A) | Manual de otra red (B) | Sin manual (C) |
|---|---|---|---|
| Claude Opus 5.5 | **0,914** [0,861; 0,956] | 0,510 [0,344; 0,625] | 0,720 [0,701; 0,823] |
| Claude Sonnet 5.5 | **0,807** [0,730; 0,885] | 0,527 [0,394; 0,643] | — |

| Hipótesis | Diferencia [IC 95 %] | |
|---|---|---|
| K1 Opus A − B | +0,404 [0,288; 0,557] | **Sí** |
| K2 Opus A − C | +0,195 [0,057; 0,235] | **Sí** |
| K3 Sonnet A − B | +0,280 [0,178; 0,432] | **Sí** |

**Se confirma lo que el exp. 19 solo había visto a posteriori.** Fijados la máquina y el tipo de fallo, el manual que escribió cada red dice cuáles de las redes fallarán, con un AUC de 0,91. Si se le da el manual de otra red, el acierto cae al azar (0,51). Pasa igual con dos predictores distintos, y también con redes escritas por un LLM de otro fabricante (Qwen).

## Secundario (AUC global, como en el exp. 19)
- Opus: A 0,852, B 0,806, C **0,891**. Sin manual, C acierta mejor *qué máquinas y qué tipos de fallo* son difíciles. Con manual, A acierta mejor *qué red* fallará dentro de cada uno.
- Sonnet: A 0,876, B 0,817.
- En T1 (CWRU) se repite la misma dirección, pero solo hay 6 combinaciones y los IC son anchos.

## Exploratorio: por autor de la red (AUC dentro de máquina × resultado, predictor Opus A)
| Autor de la red | Redes | AUC |
|---|---|---|
| Opus | 10 | 0,90 |
| Sonnet | 15 | 0,83 |
| Qwen | 10 | 0,97 |

Con el manual de otra red, el acierto queda entre 0,41 y 0,60 para los tres autores.

## Límites
- Todos los predictores son de Anthropic. Qwen escribió redes, pero no predijo; un predictor Qwen exigiría pagar el servidor.
- Hay solo 12 combinaciones de máquina × resultado con fallos y aciertos.
- Los umbrales de los resultados binarios se fijaron en el exp. 19.
- En la medida global, el predictor sin manual calibra mejor las máquinas que el que lo tiene.
