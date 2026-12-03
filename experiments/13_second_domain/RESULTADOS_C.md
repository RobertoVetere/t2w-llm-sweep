# Exp. 13, protocolo v3, parte C: el arreglo con un solo error en un motor nuevo (3 dic 2026)

`eval13C.py` -> `resultsC.json`. Motor WEG (1 CV, 2 polos, 60 Hz, una fase, ventanas de 1 s). La red de física v1 falla en
él; llega **un** arranque con la barra rota más 5 sanos; el LLM arregla la red razonando (como mucho 2 iteraciones).
Prueba: 50 sanos y 79 de 10 mm que no están en la reserva, cargas 50-75 %, **sin calibrar**. 5 sorteos por LLM.

## Resultado principal (T3, WEG, sin calibrar; media de 5 sorteos)

| Red | Barra rota detectada | Falsa alarma en sanos | Exactitud equilibrada |
|---|---|---|---|
| v1, física sin datos | 0 % | 100 % | 0,00 |
| **Arreglo de Opus 5.5 (un caso)** | **64 %** | **3 %** | **0,80** |
| **Arreglo de Sonnet 5.5 (un caso)** | **58 %** | **3 %** | **0,77** |
| Gradiente anclado (por defecto) | 14 % | 2 % | 0,56 |
| Gradiente anclado (mejor de 18, elegida mirando la prueba) | | | 0,60 |
| CNN con los 6 casos (5 semillas) | 19 % | 14 % | 0,52 |
| Regla de libro | 100 % | 100 % | 0,50 |
| Parche de prototipo | 0 % | 100 % | 0,00 |

Diferencia LLM - rival, IC 95 % por remuestreo pareado de sorteos:
- **Opus:** +0,24 [0,18; 0,33] frente al gradiente por defecto; +0,21 [0,15; 0,26] frente al mejor gradiente; +0,28
  [0,20; 0,36] frente a la CNN; +0,30 [0,24; 0,37] frente a la regla de libro.
- **Sonnet:** +0,22 [0,17; 0,27]; +0,18 [0,11; 0,25]; +0,25 [0,18; 0,32]; +0,27 [0,21; 0,34].

## Hipótesis
| | Opus | Sonnet |
|---|---|---|
| HC1: barra rota +30 puntos sobre v1 | **sí** (+64) | **sí** (+58) |
| HC2: exactitud equilibrada ≥ 0,70 | **sí** (0,80) | **sí** (0,77) |
| HC3: mejor que cada rival, IC > 0 | **sí** | **sí** |
| HC4: no rompe los otros motores | **no** | **no** |

**HC4 en detalle:**
- LIMAN-C queda intacto con los 10 arreglos: 1,00, igual que v1.
- En MCC5 el acierto medio en averías baja 27 puntos (Opus) y 26 (Sonnet).
  - Casi todo es la excentricidad, que pasa del 78 % al 21 % (Opus) y al 0 % (Sonnet).
  - Con Opus, la barra rota en MCC5 baja del 100 % al 76 %. Dos de sus cinco arreglos endurecen el detector.
- A la vez, los sanos de MCC5 pasan del 50 % al 68 % (Opus) y al 87 % (Sonnet): se corrige también allí la falsa alarma de
  v1.
- Es el mismo efecto que en la parte B. En un motor de 2 polos, la línea de excentricidad cae sobre el armónico 2f. Los
  arreglos dejan de leerla y la excentricidad de MCC5 (también de 2 polos) se queda sin detector. Parte de lo que v1
  "detectaba" allí era ese armónico, porque también lo marcaba en los sanos.

## Comprobaciones de que el arreglo detecta la avería y no la sesión
- **Curva frente a la profundidad** (0 a 10 mm, cargas 50-75 %, media de Opus): 3, 3, 5, 7, 6, 4, 11, 17, 44, 63 y 63 %.
  - Sube con la avería. Si el arreglo hubiera aprendido la sesión de grabación, daría la misma alarma de 3 a 10 mm, que
    se grabaron en la misma sesión.
  - Spearman entre profundidad y alarma (3-10 mm): de 0,81 a 0,95 con Opus y de 0,67 a 0,90 con Sonnet.
- **En vacío (carga 0)**, donde la física dice que no se puede ver, apenas avisa (0-12 %). Excepción: el arreglo de Sonnet
  semilla 401, que da 38-44 % en vacío, también en sanos.
- **Calibrado** (regla del exp. 09, secundario): exactitud equilibrada de 0,80 (Opus) y 0,78 (Sonnet).

## Cómo se llegó
- 10 de 10 arreglos se aceptaron en la primera iteración. En la segunda, 8 de 10 agentes escribieron STOP: no había más
  cambios con justificación física y no querían ajustar umbrales a un solo caso. 2 de Opus mejoraron la robustez.
- Un arreglo (Sonnet, semilla 405) no logró separar su caso de barra rota y lo dijo; aun así arregló la falsa alarma de
  excentricidad.
- Todos los arreglos hicieron lo mismo con la excentricidad: descartar las líneas que no se pueden separar de un armónico
  de la red con la resolución de la ventana.
- Para la barra rota usaron caminos distintos: suelo de ruido local, puerta estadística según las celdas buscadas,
  quitar la exigencia de la banda superior por la inercia del alternador, o demodulación.

## De dónde sale la ganancia
- Tres arreglos de Sonnet (semillas 403, 404 y 405) dan exactamente lo mismo: 0,77, con 54 % de barra rota y 0 % de falsa
  alarma. El de la semilla 403 solo tocó la excentricidad, y el de la 405 no logró separar su caso de barra rota.
- Así que **la mayor parte de la ganancia viene de arreglar la falsa alarma de excentricidad**: el detector de barra rota de
  v1 ya acertaba en la mitad de las ventanas, pero quedaba tapado.
- Los arreglos que además cambiaron la barra rota llegan más lejos: Opus semilla 405 da 0,91 y Sonnet semilla 402, 0,88.
- Lo que hace el LLM con un solo error es **diagnosticar por qué falla la red** (el armónico 2f leído como excentricidad)
  y corregir esa causa sin tocar lo demás. Ninguno de los rivales lo consigue: el gradiente y la CNN no tienen dónde
  encontrar esa causa en 6 casos.
