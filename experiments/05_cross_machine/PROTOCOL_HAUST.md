# Protocolo 05: transferencia a otra máquina sin casos nuevos (prueba limpia HAUST-LDV)

Congelado antes de descargar ningún fichero de señal de HAUST-LDV. Solo se han leído sus metadatos públicos.

## Pregunta
Lo aprendido a partir de los 20 casos de CWRU, ¿sirve en una máquina distinta sin ningún caso etiquetado de ella?
Comparamos lo que escribió el LLM (red v1 y su edición iter3, exp. 04) con lo que aprendió el gradiente con esos mismos 20 casos.

## Por qué HAUST-LDV
- Publicado el 5 de agosto de 2026 (Mendeley, 10.17632/3d5kcz83ny.1), versión 1: posterior a la fecha de corte
  del LLM (junio de 2026). No puede estar en sus datos de entrenamiento.
- Otro laboratorio (Henan University of Science and Technology), otro rodamiento (SKF 6206), otro sensor
  (vibrómetro láser, mide velocidad), defectos por picado de 3 tamaños, 2 cargas.

## Qué se ha mirado antes
Piloto exploratorio con VIT SpectraQuest (`pilot_vit.py`, resultados en `results_pilot_vit*.json`).
Ninguna red se modifica después del piloto: se evalúan v1 e iter3 tal como quedaron el 5 de noviembre.

## Datos y cadena (fijados a priori)
- Los 20 ficheros CSV (cargas A y B; sana, IR, OR, bola; 34 s a 48 kHz, 1804 rpm medidas).
- Si un CSV tiene varias columnas, se usa la última (la señal). Se resta la media.
- Velocidad -> aceleración: primera diferencia por la frecuencia de muestreo (el análisis de envolvente
  se hace sobre aceleración; es la conversión estándar).
- Ventanas de 0,5 s sin solapamiento.
- Geometría nominal de catálogo del SKF 6206, ya que el conjunto no la da: 9 bolas, diámetro de bola 3/8 in,
  diámetro primitivo (30 + 62)/2 = 46 mm = 1,811 in, ángulo de contacto 0.
- Línea base sana (lo que tiene cualquier programa de mantenimiento): el primer 25 % de las ventanas del fichero
  sano de cada carga. Esas ventanas NO se evalúan. La señal de cada carga se reescala para que la mediana del nivel
  A de su línea base iguale al nivel sano de CWRU (0,0466). Se aplica a todos los métodos que reciben la señal.

## Métodos (todos con los 20 casos de CWRU del exp. 04, ninguna etiqueta de HAUST)
1. **LLM iter3 + línea base** (método principal).
2. LLM v1, solo geometría. 3. LLM iter3 sin línea base.
4. Gradiente: red escrita + ajuste (hand_ft), corrección lineal sola, CNN: 5 semillas cada uno
   (semillas fijas de torch y numpy). La CNN se evalúa con y sin el reescalado de línea base.

## Hipótesis y criterio (decididos ahora)
- H1: la exactitud equilibrada (4 clases) de LLM iter3 + línea base supera a la media del mejor método por gradiente.
- H2: supera al azar (25 %) por más de 10 puntos.
- Se informa también: acierto por clase, falsas alarmas, resultado por carga y por tamaño de defecto.
- Una sola evaluación (`eval_haust.py`, congelado en este mismo commit). Se publica salga lo que salga.

## Desviación (antes de ejecutar la evaluación)
Al descargar los datos, el formato resultó distinto del previsto: los CSV van separados por `;` con las columnas
`time;side1;env1;`. `env1` es una envolvente calculada por el instrumento, no la señal, así que la regla
"usar la última columna" no aplica. Se usa `side1`, la señal de velocidad del vibrómetro, que es lo que la regla
pretendía. Decisión tomada viendo solo la cabecera y el formato del fichero, sin ningún resultado.
