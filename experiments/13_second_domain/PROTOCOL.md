# Experimento 13: el mismo ciclo en otro dominio físico (corriente del motor de inducción)

Congelado el 3 dic 2026, **antes de leer ningún valor de LIMAN-C ni del motor WEG** (solo su documentación y los índices
de metadatos: recuentos, cargas, tiempos de arranque y marcas de calidad que publican los autores) y antes de crear ningún
sandbox o red. Lo único medido hasta ahora es la viabilidad en MCC5 (`FEASIBILITY.md`), que es la máquina de desarrollo.

## Objeción que este experimento quiere cerrar
"Funciona porque la física de un rodamiento es sencilla y el LLM se sabe las fórmulas." Se repite el ciclo completo en
otra física, otra señal y otras máquinas, sin cambiar el método:
red escrita desde la física sin datos → llega **un solo error** de una avería que no ve → un LLM la arregla razonando
→ el arreglo se lleva, sin tocarlo, a dos motores de otros fabricantes publicados después de la fecha de corte del modelo.

## Datos
Todo se lleva a **3200 Hz** antes de entrar en las redes (MCC5: `scipy.signal.decimate` por 4, FIR de fase cero;
LIMAN-C: `resample_poly` 25/32; WEG: ya está a 3200 Hz). Las redes reciben ventanas de 1 a 4 s.

- **MCC5-THU Motor (desarrollo, papel de CWRU).** Ficheros de par 0-40 Nm a 1000, 2000 y 3000 rpm, corrientes de las tres
  fases (columnas 7-9). Ventanas de 4 s con paso de 2 s cuyo par medio en valor absoluto supera el 80 % del percentil 99
  del fichero (como en `FEASIBILITY.md`). Clases del escenario: sano, barra rota (BRB), desequilibrio de tensión (VU, 4 %)
  y excentricidad estática (SE, 25 % y 50 %, una sola clase). Las averías que no se ven con las firmas de libro
  (devanado, excentricidad dinámica, eje doblado) quedan fuera; se informa solo de su tasa de alarma, sin hipótesis.
  - Reserva de casos: las ventanas de **2000 rpm**.
  - Prueba (T1 de este experimento): **1000 y 3000 rpm** (otra frecuencia de alimentación: 16,7 y 50 Hz), solo ventanas
    que empiezan a partir del segundo 45. Línea base sana para la regla de alarma: ventanas sanas de esas velocidades
    que terminan antes del segundo 45.
  - Metadatos de máquina: P = 1 (discrepancia con el artículo, ver `FEASIBILITY.md`); deslizamiento asignado 0,04 (máximo
    medido a par alto en la viabilidad: 1,1-4,2 %).
- **LIMAN-C (prueba limpia 1; Mendeley 10.17632/kccmrf3864.1, 25 ago 2026).** Motor AIR 80B4: 1,5 kW, 380 V, 50 Hz,
  P = 2, deslizamiento asignado 0,073 (`nominal_motor_configuration.yaml`). 4 s a 4096 Hz por grabación, una ventana por
  grabación. Fases según `phase_mapping.yaml` (A = canal 1, B = canal 3 desplazado +1 muestra, C = canal 2); huecos de hasta
  3 muestras interpolados según su política publicada. Escala de amplitud desconocida (las redes deben ser invariantes a
  escala).
  - **Principal:** cargas 60, 80 y 100. Barra rota = G1; sano = G2. Para cada carga, las grabaciones de G2 se ordenan por
    `recording_id`: la primera mitad es la línea base de la regla de alarma y la segunda mitad entra en la prueba.
  - Secundario, sin hipótesis: todas las cargas; tasa de alarma de barra rota en G3 (rodamiento) y G4 (cortocircuito).
  - Salvedad declarada por los autores: cada clase es un motor distinto, así que clase y motor se confunden.
- **Motor WEG con una barra perforada (prueba limpia 2; Zenodo 24042759, 7 nov 2026).** 1 CV, 220 V, 60 Hz, P = 1,
  28 barras; solo la fase A, así que la entrada tiene un canal. Deslizamiento asignado 0,042 (valor típico de placa para un
  motor de 2 polos de esta potencia a 60 Hz; no se ajusta). Son arranques directos de 5-10 s; se usa **el último segundo
  utilizable** (hasta `usable_until_sample`), y solo si empieza al menos 0,2 s después del fin del arranque
  (`current_onset_ms` + `run_up_time_s` del índice). Se excluyen los registros con `anomalous_start`,
  `run_up_unfinished_at_5s`, `switching_spike` o `run_up_time_reliable` falso. (Con el índice: 1487 registros válidos;
  sano y 10 mm, prácticamente todos.)
  - **Principal:** cargas del 50 y 75 %, sano ("Buen estado", 0 mm) frente a barra rota del todo (10 mm). Línea base:
    registros sanos 1-25 de cada carga; prueba: sanos 26-50 y todos los de 10 mm.
  - Secundario, sin hipótesis: curva de alarma frente a la profundidad (1-9 mm) y la carga del 0 % (en vacío el
    deslizamiento es casi nulo y la física dice que las bandas no se separan de la fundamental).
  - Salvedades de los autores: sano, 1 mm y 2 mm se grabaron en otra sesión y otro montaje; la carga es la consigna del
    alternador; la pinza solo está especificada desde 40 Hz.
- Los modelos usados tienen fecha de corte en junio de 2026: no pueden haber visto los datos de LIMAN-C ni del WEG.
  El montaje de LIMAN-C aparece descrito en arXiv 2506.08412 (2025), sin datos.

## Paso 1: la red desplegada, escrita desde la física sin datos
Un agente (Claude Opus 5.5) con el prompt fijo `PROMPT_v1.md`, en un sandbox **sin ningún dato** (/tmp/wsp13/v1_build),
escribe `current_v1.py`: una red de PyTorch con 4 logits (sano, BRB, VU, SE) cuyos pesos salen de la física de la
corriente del motor (bandas (1 ± 2s)f, secuencia inversa, bandas f ± fr). Puede generar señales sintéticas propias para
probar el código. Todo el código específico de la barra rota va entre las marcas `# >>> BRB` y `# <<< BRB`.
- `make_blind13.py` borra ese bloque y deja el logit de BRB constante y perdedor → `blind_BRB.py`, la red desplegada.
- `current_v1.py` completa queda como **referencia** (lo que da la física de libro sin ningún dato), no como rival.
- Comprobación única, solo en MCC5 2000 rpm: si `current_v1.py` falla al ejecutarse o da falsa alarma en más de la mitad
  de las ventanas sanas, se repite **una vez** con otro agente y el mismo prompt, y se informa. No se itera sobre v1.

## Paso 2: el arreglo con un solo error (k = 1, como los exp. 10 y 11)
Por sorteo (semillas 201-205): una ventana de barra rota de 2000 rpm (todas son errores de la red ciega) y 5 sanas de
2000 rpm. Cada sandbox recibe solo esos 6 casos (tres fases, 3200 Hz), el código de `blind_BRB.py`, su informe de fallos
y el prompt fijo `PROMPT.md`, con las mismas reglas y la misma lista de construcciones prohibidas que el exp. 11. Como
mucho 2 iteraciones; el agente puede parar con STOP.md. Se le dice que la red se llevará a otras máquinas, algunas con una
sola fase, así que el detector nuevo debe funcionar solo con la fase A.
- LLM: Claude Opus 5.5 (agente por defecto) y Claude Sonnet 5.5 (agente `sonnet`), mismos casos por semilla.
  10 sandboxes. Mismo fabricante: límite declarado (el exp. 12 cubre otros fabricantes en rodamientos).
- Aislamiento como en el exp. 11: sandboxes en /tmp/wsp13, y mientras trabajan los agentes el repositorio y los datos se
  mueven a una ruta oculta (`hide.sh` / `unhide.sh`). De buena fe, no criptográfico.

## Rivales (reciben exactamente los mismos 6 casos y los mismos metadatos de máquina)
Representación común z: espectro de la fase A (Hann, relleno con ceros por 8) en dB respecto a la fundamental f1 (pico
mayor entre 10 y 80 Hz), interpolado en r = f/f1 de 0,80 a 1,20 con paso 0,001 (401 valores). Es la zona de las bandas de
barra rota en coordenadas normalizadas, así que el rival por gradiente tiene acceso directo a la firma.
- **Gradiente anclado:** logits = logits de la red ciega + W·z, W a cero al empezar; Adam, entropía cruzada en los 6 casos.
  Rejilla lr {1e-3, 1e-2, 1e-1} × pasos {100, 300, 1000} × weight decay {0, 1e-2}; por defecto lr 1e-2, 300 pasos,
  wd 1e-2. Se informa además la mejor de la rejilla elegida mirando la prueba (ventaja máxima, sin hipótesis).
- **Regla de libro:** donde la red ciega dice sana, se busca en la fase A el máximo local en (1 - 2s)·f1 con
  s entre 0,25 y 1,5 veces el deslizamiento asignado y a no menos de 2/T de f1 (T, duración de la ventana); barra rota si
  pasa de -45 dB respecto a la fundamental (escala práctica habitual de MCSA: -45 a -50 dB, dudoso; por encima, barras
  rotas). Fijada ahora, sin ajustar.
- **Parche de prototipo** (como el exp. 10, con z): donde la red ciega dice sana, BRB si se parece más (coseno) al caso de
  barra rota que a la media de los sanos.
- **CNN** (5 semillas) sobre z: 2 convoluciones 1D (8 y 16 canales, núcleo 9, ReLU), máximo global, lineal a 4; Adam
  lr 1e-3, 300 pasos, wd 1e-2, entropía cruzada con pesos por clase.
- Referencias, no rivales: la red ciega y `current_v1.py` completa.

## Evaluación
- **T1 = MCC5 a 1000 y 3000 rpm**, sin calibrar (argmax) y con la regla de alarma del exp. 09. Exactitud equilibrada de
  4 clases; acierto por clase.
- **T2 = LIMAN-C** y **T3 = WEG**, con la regla de alarma del exp. 09 (percentil 95 del margen en la línea base sana,
  por condición: carga en LIMAN-C y WEG, velocidad en MCC5). Métrica: exactitud equilibrada sano/barra rota, donde una
  ventana de barra rota solo es acierto si la decisión es BRB y una ventana sana solo es acierto si no salta ninguna
  alarma. También, sin hipótesis: el AUC del margen BRB - sano (sin umbral) y la falsa alarma de cada clase.
- Intervalos del 95 % por remuestreo pareado de los 5 sorteos (10 000 remuestreos), como en el exp. 11.

## Hipótesis (para cada LLM; se publican todas, salgan como salgan)
- H1. En T1, sin calibrar, el acierto en barra rota sube al menos 20 puntos sobre la red ciega (media de sorteos).
- H2. En T1, sin calibrar, el acierto medio de sano, VU y SE no baja más de 5 puntos respecto a la red ciega.
- H3. En T1, sin calibrar, la exactitud equilibrada del LLM supera a cada rival (gradiente anclado por defecto, regla de
  libro, prototipo, CNN) con el IC 95 % de la diferencia por encima de 0.
- H4. En T2 (LIMAN-C, cargas 60-100), con la regla de alarma, la exactitud equilibrada sano/BRB del LLM supera a cada
  rival con el IC 95 % por encima de 0, y el acierto en barra rota sube al menos 20 puntos sobre la red ciega.
- H5. Lo mismo que H4 en T3 (WEG, cargas 50-75 %, sano frente a 10 mm).
Sin hipótesis, pero se informa siempre: la comparación con `current_v1.py` completa (¿aporta el caso único algo sobre la
física de libro sola?) y con el gradiente en su mejor configuración.

## Prueba rápida (antes de lanzar nada más)
1. Paso 1 completo (es un solo agente) y su comprobación en MCC5 2000 rpm.
2. Un sandbox (Opus, semilla 201), una iteración, con el aislamiento activo.
3. Evaluación de ese sorteo **solo en T1**. Criterio para seguir: acierto en barra rota de al menos 33 % y falsa alarma
   en sanos de como mucho 20 %, sin calibrar. Si no se cumple, no se lanza el resto: se documenta y, si se cambia algo,
   se escribe y se sube una versión nueva de este protocolo antes de tocar nada.
4. Los cargadores de LIMAN-C y WEG se prueban solo con formas, huecos y recuentos (`test_loaders13.py`, que no calcula
   espectros ni puntuaciones). Los valores de T2 y T3 se tocan por primera vez en la evaluación completa.
El resultado de la prueba rápida se incluye en los resultados.

## Incidencias y prueba rápida (3 dic 2026; nada de LIMAN-C ni WEG se ha tocado)
1. **Nota técnica en el prompt de v1.** Al prompt de `PROMPT_v1.md` se le añadió una línea final sobre la sangría de las
   marcas `# >>> BRB` / `# <<< BRB` (para poder borrar el bloque de forma mecánica) y sobre las librerías disponibles.
   No cambia la tarea.
2. **v1, primer intento: rechazado por la comprobación preregistrada.** Falsa alarma en el 92 % de las ventanas sanas
   de 2000 rpm (22 de 24 sanas como barra rota). Se repitió una vez con otro agente y el mismo prompt, como dice el
   protocolo. El segundo intento pasa: 0 % de falsa alarma, barra rota 24/24, VU 24/24, SE 27/48 en 2000 rpm. Ese es el
   `current_v1.py` desplegado. Los dos intentos están en `runs/`.
3. **Aislamiento.** Antes de lanzar el agente de arreglo, el sandbox de v1 (que contiene el detector de barra rota) se
   sacó de /tmp/wsp13, para que no estuviera al lado.
4. **Prueba rápida (Opus, semilla 201, una iteración): NO cumple el criterio y no se lanza el resto.** Ver `PRUEBA_RAPIDA.md`.
