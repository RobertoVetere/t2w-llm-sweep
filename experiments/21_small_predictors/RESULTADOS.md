# Experimento 21: predictores pequeños y de otros fabricantes — resultados (8 dic 2026)

Mismas 35 redes, máquinas y verdad que el exp. 20. Cada red se predijo con una llamada aparte, a temperatura 0. Las casillas mal devueltas fueron 0 de 1190 en Qwen3.8-27B y Qwen3-4B, y 15 de 1190 en la condición B de Gemma.

AUC medio dentro de cada combinación máquina × resultado, en T2-T6:

| Predictor | Manual propio (A) | Manual de otra red (B) | A − B [IC 95 %] | |
|---|---|---|---|---|
| Qwen3.8-27B | 0,614 | 0,511 | +0,103 [−0,023; 0,252] | S1 **no** |
| Gemma 4 E4B | 0,603 | 0,551 | +0,052 [−0,067; 0,192] | S2 **no** |
| Qwen3-4B | 0,542 | 0,560 | −0,017 [−0,109; 0,125] | S3 **no** |
| *(exp. 20) Claude Opus 5.5* | *0,914* | *0,510* | *+0,404* | |
| *(exp. 20) Claude Sonnet 5.5* | *0,807* | *0,527* | *+0,280* | |

## Cómo leerlo
- **No se confirma que cualquier modelo pueda leer el manual.** Con este montaje, los tres modelos se quedan en el
  0,54-0,61 dentro de máquina × resultado, aunque Qwen3.8-27B apunta en la misma dirección (+0,10, sin significación).
- **El montaje no es igual que en el exp. 20.** Aquí cada red se predice sola, en una llamada y sin herramientas. Opus
  y Sonnet veían las 35 a la vez, podían compararlas y escribían scripts para asignar probabilidades. Con este diseño
  no se puede separar el efecto del tamaño o el fabricante del efecto del montaje.
- Lo que sí queda: el resultado del exp. 20 depende, al menos en parte, del predictor y de cómo trabaja. No es una
  propiedad que cualquier lector saque del texto sin más.
- Siguiente paso, si se quiere separar las dos causas: Qwen3.8-27B con el mismo montaje de agente que Opus (las 35
  redes a la vez y con herramientas, como en el exp. 12), o bien Opus en el montaje de una llamada por red.
