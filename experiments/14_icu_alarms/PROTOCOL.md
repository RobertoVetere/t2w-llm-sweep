# Experimento 14: tercer dominio, las falsas alarmas de taquicardia ventricular en la UCI

Congelado el 3 dic 2026, **antes de leer ningún valor de señal** de VTaC ni del Holter (solo documentación, la lista de
particiones y etiquetas de VTaC, y las cabeceras de los registros: canales, frecuencia, duración, clase de ruido y eventos).
Contexto y fuentes en `PLAN.md`.

## Pregunta
¿Funciona el ciclo de los exp. 10-13 en un dominio fisiológico? Es decir: una red escrita desde la fisiología, sin datos;
llega **un solo error**; un LLM la arregla razonando; y el arreglo sirve en pacientes y aparatos que no vio.

## Datos y entrada común
- **VTaC v1.0.** Se descargaron la partición de prueba oficial completa (482 alarmas: 137 verdaderas y 345 falsas) y las
  alarmas de 350 registros de pacientes de la partición de entrenamiento, elegidos al azar con semilla 0 (749 alarmas;
  lista en `data/VTAC/downloaded_events.csv`).
  - **Reserva de desarrollo** = esas 749 alarmas. **Prueba T1** = la partición de prueba oficial (otros pacientes).
- **Noise Holter Database (prueba limpia T2, publicada el 17 nov 2026).** Ninguna cabecera lleva una TV (solo
  extrasístoles ventriculares, dobletes, fibrilación y flutter auricular, taquicardias supraventriculares, bloqueos…), y
  muchos segmentos tienen ruido real (N1 y N2).
  - Se usa para medir lo que más importa en la fatiga de alarmas: **cuántas veces la red confirmaría una TV donde no la
    hay**, por clase de ruido y por tipo de evento.
  - La sensibilidad a la TV no se puede medir aquí; se mide en T1.
- **Entrada de las redes:** `x` de forma (B, 4, N) a 250 Hz.
  - Canales: [ECG principal, ECG secundario, pletismografía (PLETH), presión arterial (ABP)].
  - Un canal todo a cero significa "no disponible".
  - Cada canal en sus unidades físicas (ECG en mV), con la escala real variable entre aparatos.
  - VTaC:
    - ECG principal = II si existe, si no la primera derivación.
    - ECG secundario = V si existe, si no otra derivación distinta.
    - **Ventana: los 16 s que terminan en el inicio de la alarma** (muestras 71 000 a 75 000 de 90 000).
  - Holter: las dos derivaciones (o una), remuestreadas de 200 a 250 Hz, todo el segmento si dura de 5 a 16 s (los de
    más de 16 s, sus últimos 16 s; los de menos de 5 s, fuera). Sin pulso.
- **Salida:** 2 logits, [falsa alarma, TV verdadera]. Se confirma la TV si el segundo gana.

## Parte A: la red de fisiología, sin datos
- Un agente (Claude Opus 5.5) con el prompt fijo `PROMPT_v1.md`, en un sandbox sin datos, escribe `icu_v1.py`.
  - Contenido esperado: detección de QRS, latido ventricular, la regla de TV (5 o más latidos ventriculares seguidos a
    más de 100 lpm), corroboración por el pulso y calidad de señal.
  - Comprobación única en la reserva de desarrollo: si falla al ejecutarse, o su exactitud equilibrada es menor de 0,55,
    se repite una vez con otro agente y el mismo prompt.
- **Rival basado en datos:** CNN 1D sobre las 4 señales (submuestreadas a 125 Hz), entrenada con las 749 alarmas de la
  reserva, 5 semillas.
  - Arquitectura: 3 convoluciones (16, 32 y 64 canales, núcleo 7, paso 2, ReLU), máximo global y lineal a 2.
  - Entrenamiento: Adam lr 1e-3, wd 1e-3, 30 épocas, lotes de 64, entropía cruzada con pesos por clase.
- **Referencia publicada** (no rival, otra partición y miles de casos): AUROC de hasta 0,95 en VTaC (arXiv 2609.12365).
- Métricas:
  - T1: exactitud equilibrada, sensibilidad a la TV verdadera y proporción de falsas alarmas suprimidas, con IC del 95 %
    por remuestreo de alarmas; AUC del margen.
  - T2: proporción de segmentos donde se confirmaría una TV, total y por clase de ruido.
- **Hipótesis A:**
  - **HA1.** En T1, la exactitud equilibrada de v1 es al menos 0,65 (límite inferior del IC).
  - **HA2.** En T1, v1 confirma al menos el 85 % de las TV verdaderas.
  - **HA3.** En T2, v1 confirmaría una TV en como mucho el 10 % de los segmentos limpios y N1.
  - **HA4.** En T2, v1 confirma menos que la CNN entrenada con VTaC (IC de la diferencia por debajo de 0). Es la prueba de
    transferencia a otro aparato y otro entorno.

## Parte B: arreglar la red con un solo error
- **El error:** una falsa alarma de la reserva que v1 confirma como TV, con la etiqueta "falsa" del experto.
- **Acompañantes:** 5 alarmas de la reserva que v1 resuelve bien (2 TV verdaderas y 3 falsas, si las hay), de **otros
  pacientes** que el error.
- Semillas 501-505. Las 4 señales de 16 s de cada caso, el código de v1 y su informe.
- Agentes: prompt fijo `PROMPT.md`, mismas reglas y construcciones prohibidas que los exp. 11-13, como mucho 2
  iteraciones, STOP.md permitido. Claude Opus 5.5 y Claude Sonnet 5.5, mismos casos: 10 sandboxes.
- Aislamiento: sandboxes en /tmp/wsp14; el repositorio y los datos, ocultos mientras trabajan.
- **Rivales con los mismos 6 casos:**
  - **Gradiente anclado:** logits = logits de v1 + W·z.
    - z: espectro de potencia en dB de cada canal entre 0,5 y 40 Hz, con paso de 0,5 Hz (4 × 80 valores; cero si el
      canal falta).
    - Rejilla y valor por defecto como en el exp. 11; se informa también la mejor configuración mirando la prueba.
  - **Parche de prototipo:** donde v1 confirma, se rechaza si z se parece más (coseno) a la media de las falsas de los
    casos que a la de las verdaderas.
  - **CNN** con los 6 casos (la arquitectura de la parte A, 200 pasos, 5 semillas).
  - Referencia: v1 sin tocar.
- **Hipótesis B** (para cada LLM; media de 5 sorteos; IC por remuestreo pareado de sorteos):
  - **HB1.** En T1, la proporción de falsas alarmas suprimidas sube al menos 10 puntos sobre v1, y la sensibilidad a la
    TV no baja más de 5 puntos.
  - **HB2.** En T1, la exactitud equilibrada del LLM supera a cada rival (gradiente por defecto, prototipo, CNN) con el
    IC de la diferencia por encima de 0.
  - **HB3.** En T2, la proporción de confirmaciones de TV no sube más de 2 puntos respecto a v1.
- Se publica todo, salga lo que salga.

## Pruebas rápidas (sin tocar T1 ni T2)
1. **Parte A:** v1 y su comprobación en la reserva de desarrollo.
2. **Parte B:** un sandbox (Opus, semilla 501), una iteración, evaluado en las alarmas de la reserva de pacientes que no
   están en sus casos. Criterio para seguir: falsas alarmas suprimidas +5 puntos o más, y sensibilidad sin bajar más de
   5 puntos. Si no, se para y se documenta.
3. Después, el resto de sandboxes y la evaluación completa en T1 y T2, en un solo paso.

## Incidencias
1. **Nota técnica en el prompt de v1:** se añadió una línea sobre las librerías disponibles y el tiempo de ejecución en CPU.
   No cambia la tarea.
2. **La prueba rápida de la parte B no cumple el criterio** (`PRUEBA_RAPIDA.md`) y no se lanza. Se sustituye por la parte B
   de `PROTOCOL_v2.md`, escrita antes de tocar T1 o T2.
