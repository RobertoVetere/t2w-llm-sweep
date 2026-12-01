# Experimento 06: bucle automático con 5 sorteos y más máquinas limpias

Congelado antes de lanzar ningún agente y antes de descargar los datos de las máquinas nuevas.

## Objetivo
Responder a las tres debilidades principales de los experimentos 04 y 05:
1. **Un solo sorteo de los 20 casos.** Aquí, 5 sorteos nuevos (semillas 1 a 5; la semilla 0 es la del exp. 04).
2. **Ediciones hechas dentro de una sesión de trabajo.** Aquí, un bucle automático: cada iteración la hace un agente
   nuevo de Claude Opus 5.5, sin memoria de las sesiones anteriores, con un prompt fijo (`PROMPT.md`), y el arnés
   (`harness.py`) genera los informes, comprueba las reglas por código y guarda todo.
3. **Una sola máquina limpia.** Aquí, además de HAUST-LDV, dos conjuntos publicados después de la fecha de corte del LLM.

## El bucle (por sorteo)
- Sandbox por sorteo, `runs/draw_k/`, con solo esto: los 20 casos (`cases.npz`), el código de la red desplegada v1
  (`t2w_base.py`, copia de `handnet.py`) y el informe de fallos de v1 sobre esos 20 casos.
- Iteración 1: un agente nuevo lee el sandbox y escribe `iter1.py` (clase `Net(rpm)`) y `REASONING_iter1.md`.
- El arnés comprueba las reglas (abajo), ejecuta la red sobre los 20 casos y escribe `report_iter1.md`.
- Iteración 2: otro agente nuevo lee todo el sandbox y escribe `iter2.py` o `STOP.md` si no ve una mejora con
  explicación física. Máximo 2 iteraciones. La red final es la última escrita.
- El agente puede analizar las 20 señales con cualquier herramienta y ejecutar su red sobre ellas, como en el exp. 04.
- Se le pide trabajar solo dentro de su sandbox y no leer nada fuera de él ni de internet. No podemos imponerlo
  técnicamente ni exportar el registro completo de sus herramientas; lo declaramos como limitación.

## Reglas (comprobadas por código en cada fichero que escribe el agente)
Prohibido: descenso de gradiente, optimizadores, ajustes por mínimos cuadrados o regresión, búsquedas automáticas que
puntúen candidatos sobre los 20 casos, y copiar casos o estadísticas de casos en los pesos en tiempo de construcción.
El comprobador rechaza el fichero si contiene: `backward(`, `torch.optim`, `.fit(`, `lstsq`, `linalg.solve`, `minimize`,
`curve_fit`, `sklearn`, `autograd`, `requires_grad=True`, `polyfit`, `np.load`, `torch.load`, `open(`, `cases.npz`, `pickle`.
La red debe tomar las frecuencias de avería de `t2w_base.fault_orders()`, para que la geometría se pueda cambiar.

## Evaluación (una sola vez, al final, con `evaluate.py`, renombrado a `eval_06.py` por un choque de nombres con el exp. 01, sin cambios de lógica)
Para cada sorteo: la red final del bucle, v1, y los tres métodos por gradiente entrenados con los mismos 20 casos
(red escrita + ajuste, corrección lineal, CNN; 5 semillas, semillas fijas de torch y numpy).

Máquinas de destino:
- **T1. CWRU prueba 2** (limpia del exp. 04): misma máquina, otra frecuencia de muestreo y un tamaño no visto.
- **T2. HAUST-LDV** (Mendeley, 5 ago 2026): reglas idénticas a las del exp. 05.
- **T3. HS Aalen, SKF 6314** (Mendeley 10.17632/jr979k6j4k, 12 oct 2026): sanas, pista interior, pista exterior.
  Se excluye la corrosión (no es un defecto localizado). Rodamiento de rodillos NJ2307 solo si la documentación da su geometría.
- **T4. Rodamientos de rodillos cilíndricos** (Mendeley 10.17632/h7mwygbj5c, 4 nov 2026): sana, pista interior,
  pista exterior y rodillo. Se excluye el fallo compuesto. Solo la primera repetición de cada condición.

Reglas comunes de las máquinas nuevas (T3, T4):
- Geometría: la que dé la documentación incluida en el conjunto. Si solo da el modelo, la nominal de catálogo.
  SKF 6314 si no se da: 8 bolas de 25,4 mm, diámetro primitivo (70 + 150) / 2 = 110 mm. Si no hay ni geometría ni
  modelo, la máquina se excluye.
- Velocidad: la nominal de cada fichero. Frecuencia de muestreo: la más alta disponible, remuestreada a 48 kHz.
- Ventanas de 0,5 s; como máximo los primeros 20 s de cada registro.
- Línea base sana por condición (carga y velocidad): el primer 25 % de las ventanas sanas de esa condición, que no se evalúa.
- Métrica: exactitud equilibrada sobre las clases presentes (predicción de 4 clases; azar 25 %) y falsas alarmas.
- Los cargadores se escriben tras ver solo la estructura de los ficheros (nombres, cabeceras, metadatos) y se suben
  antes de ejecutar `evaluate.py`.

## Hipótesis (decididas ahora)
- H1. En T2, T3 y T4: la media sobre los 5 sorteos de la red del bucle con línea base supera a la media del mejor
  método por gradiente.
- H2. En T1: la media de la red del bucle no queda más de 5 puntos por debajo de la red escrita + ajuste por gradiente.
- H3. En T2, T3 y T4: v1 (sin datos) supera a la media del mejor método por gradiente.
Se publica todo, salga lo que salga.

## Incidencia (antes de evaluar T4)
La primera ejecución completa de `eval_06.py` evaluó T1-T3 y falló en T4. Primero lo atribuimos a velocidades fuera de la
rejilla de frecuencias de las redes y añadimos una regla de exclusión (commit `6e15c3c`), pero esa regla no excluía nada:
el fallo estaba en el propio script, que medía el nivel de la línea base construyendo la red a 1750 rpm con la geometría
de la máquina nueva. Se retira la regla y se corrige la medida (el nivel A no depende de la geometría ni de la velocidad).
No se ha visto ningún resultado de T4. Se repite la evaluación completa.

## Regla añadida antes de evaluar T4: redes que fallan
Una comprobación sin datos (construcción y ruido sintético) mostró que la red final del sorteo 4 da logits no finitos con
la geometría de HS Aalen (T3, ya evaluada en la ejecución cortada) y que la del sorteo 1 no se construye a 300 y 450 rpm
con la geometría de WUST (T4, sin evaluar). Regla común para todas las máquinas: si una red no se construye a una
velocidad o da logits no finitos, se cuenta como que no da alarma (predice "sana"). Se registran los fallos en
`results.json` (`failures`). En T3 esto puede cambiar las cifras del sorteo 4 respecto a la ejecución cortada; se dan ambas.
