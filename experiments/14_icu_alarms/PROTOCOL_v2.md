# Experimento 14, versión 2 de la parte B (3 dic 2026)

Escrito y subido **antes de tocar T1 (prueba oficial de VTaC) ni T2 (Holter)**, tras la prueba rápida fallida de la
parte B original (`PRUEBA_RAPIDA.md`). Todo lo demás de `PROTOCOL.md` sigue igual: datos, entrada, parte A, rivales,
reglas, aislamiento y evaluación.

## Qué cambia y por qué
En la reserva de desarrollo, v1 deja pasar 4 de cada 10 TV verdaderas. Ese es el error peligroso de este dominio, y es el
que un servicio de arreglo debería atender primero. **El error que llega ahora es una TV verdadera que v1 no confirmó**,
con la etiqueta "verdadera" del experto.
- **Casos:** el error más 5 alarmas de otros pacientes que v1 resuelve bien (2 TV verdaderas y 3 falsas).
- Semillas 511-515. Opus 5.5 y Sonnet 5.5: 10 sandboxes, como mucho 2 iteraciones.
- Mismo `PROMPT.md`, con el texto de los casos cambiado ("case 0 is a VT alarm that the experts labelled TRUE, but the
  network did not confirm it").

## Hipótesis B (sustituyen a HB1-HB3; para cada LLM, media de 5 sorteos, IC pareado por sorteos)
- **HB1.** En T1, la sensibilidad a la TV sube al menos 10 puntos sobre v1, y la proporción de falsas alarmas suprimidas
  no baja más de 5 puntos.
- **HB2.** En T1, la exactitud equilibrada del LLM supera a cada rival (gradiente anclado por defecto, prototipo, CNN con
  los mismos 6 casos) con el IC de la diferencia por encima de 0.
- **HB3.** En T2 (Holter, sin TV), la proporción de confirmaciones de TV no sube más de 5 puntos respecto a v1.
  - Subir la sensibilidad cuesta algo de especificidad. Se fija ahora el límite tolerable, sin haber mirado T2.

## Prueba rápida
Opus, semilla 511, una iteración, en las alarmas de la reserva de pacientes que no están en los casos.
Criterio para seguir: sensibilidad +5 puntos o más, y falsas suprimidas sin bajar más de 5 puntos. Si no, se para.
