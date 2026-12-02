# Experimento 09: calibrar el umbral de alarma con la grabación sana de referencia

Congelado antes de ejecutar. **Exploratorio:** la regla se pensó después de ver, en los exp. 06 y 08, que lo escrito por
el LLM da muchas falsas alarmas fuera de CWRU, y las cinco máquinas ya se han evaluado. Ninguna red se cambia.

## La regla (la misma para todos los métodos)
En mantenimiento, el nivel de alarma de una máquina se fija con una grabación de referencia en estado sano. Aquí esa
grabación ya existe: la línea base de cada condición (primer 25 % de las ventanas sanas), que nunca se evalúa.
Para cada red y cada condición:
1. margen de avería de una ventana: m = (mayor salida de avería) − (salida "sana");
2. umbral τ = máx(0, percentil 95 de m en las ventanas de la línea base de esa condición);
3. hay alarma si m > τ; si la hay, la clase es la avería con mayor salida; si no, "sana".
Con τ ≥ 0 la regla solo puede quitar alarmas, nunca añadirlas. El 95 % se fija ahora y no se cambia.
Se aplica igual al bucle (5 redes), v1, hand_ft, residual_only y la CNN (con y sin línea base); los métodos que usaban la
línea base para reescalar la señal la siguen usando igual. Una red que no se construye o da salidas no finitas sigue
contando como "sana" (regla del exp. 06).

## Máquinas
T2 HAUST-LDV, T3 HS Aalen, T4 WUST, T5 SUT-STEL, T6 MCC5-THU Motor (no limpia), con los mismos cargadores y ajustes de los
exp. 06 y 08. T1 (CWRU) no tiene línea base y no entra. Se evalúa en las mismas ventanas que en los exp. 06 y 08; sin la
regla, las cifras deben reproducir las de esos experimentos.

## Preguntas
- C1. Con la regla, ¿las falsas alarmas del bucle bajan del 15 % de media en las cinco máquinas?
- C2. Con la regla, ¿en cuántas máquinas el bucle supera al mejor método por gradiente (también con la regla)?
- C3. ¿La regla le cuesta al bucle más de 5 puntos de exactitud equilibrada en HAUST-LDV, donde ya funcionaba?

## Prueba rápida
Un sorteo y SUT-STEL con par 0 %, para comprobar el pipeline; se lanza la ejecución completa sea cual sea su resultado.

## Incidencia
La primera ejecución completa agrupó por error las 5 redes del bucle en un solo grupo: las medias son correctas, pero la
desviación entre sorteos salía 0. Se corrigió el agrupamiento (una línea) y se repitió la ejecución; la regla no cambió.
La primera ejecución se guarda como `results_run1_pooled_sd.json`.
