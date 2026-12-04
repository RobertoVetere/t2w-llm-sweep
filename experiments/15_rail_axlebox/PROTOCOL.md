# Experimento 15: el servicio de arreglo en una caja de grasa ferroviaria

Congelado el 3 dic 2026, antes de crear ningún sandbox y antes de cargar ningún dato de las pruebas limpias con las
ventanas de este experimento.
- De UPM-CITEF, que es la máquina de desarrollo, se han mirado dos cosas: `feasibility15.py` (la red v1 no ve nada) y
  `physics_check15.py` (las firmas de libro sí están).
- WUST y Aalen ya se usaron en los exp. 06-12 con otras redes. Ningún agente los ha visto, y son posteriores a la fecha de
  corte del modelo.

## Lo que ya se sabe del banco ferroviario (desarrollo)
- Banco de caja de grasa del CITEF-UPM: FAG 22205E1KC3, a 200, 350 y 500 rpm. Es el régimen de un eje de tren: 500 rpm
  con rueda de 0,9 m son unos 85 km/h.
- **La red v1 de rodamientos (exp. 01)**, cambiando solo la geometría, **clasifica como sanas todas las ventanas de 0,5 s**:
  pista exterior (OR), pista interior (IR), rodillos y avería combinada.
- **La física sí está.** En el espectro de envolvente de 20 s:
  - OR da picos en BPFO de 7 a 80 veces el fondo;
  - IR da picos en BPFI de 33 a 89 veces;
  - los rodillos dañados no aparecen en 2·BSF (la plantilla de bola de v1), sino en la frecuencia de la jaula, FTF (de 10
    a 30 veces): los rodillos dañados giran con la jaula.
- La red falla por cosas que un ingeniero corregiría: ventanas cortas para un eje lento, umbral y plantilla de rodillo.
  Es el caso de uso del servicio.

## Entrada y red desplegada
- Ventanas de **4 s a 48 kHz** (192 000 muestras); `Net(rpm)`, con la geometría en `t2w_base` (NB, DBALL, DPITCH, ANG)
  y las frecuencias de avería de `t2w_base.fault_orders()`.
- **Red desplegada:** v1 del exp. 01, sin tocar, aplicada a los ocho trozos de 0,5 s de la ventana, con la media de sus
  logits (`deployed_v1.py`). Logits [Normal, IR, B (rodillo o bola), OR].
- Geometría FAG 22205E1KC3, equivalente a los órdenes oficiales de Schaeffler (BPFO 6,1852; BPFI 8,8148; BSF 2,7015;
  FTF 0,4123): NB = 15, d/D = 0,17944, ángulo 12,3 grados.

## Datos
- **Reserva de casos (UPM-CITEF, estudio 2023, 500 rpm, 3,9 kN):** los primeros 20 s de cada fichero, 5 ventanas.
- **T1, banco ferroviario, lo que no está en la reserva:**
  - estudio 2023 desde el segundo 24 (sano, OR, IR y rodillos, F1-F4);
  - estudio 2020 completo (rodillos, 200/350/500 rpm, 1,4 kN);
  - estudio 2021 completo (OR + rodillos combinados, 200/350/500 rpm).
  Otra sesión, otra carga y otras velocidades. En el combinado, una alarma de OR o de rodillo cuenta como acierto.
- **T2, limpia: WUST**, rodamientos de rodillos cilíndricos a 300-1200 rpm, régimen lento como un eje de tren.
  - Geometría y clases como en el exp. 06; todas las repeticiones, primeros 12 s (3 ventanas) por fichero.
- **T3, limpia: HS Aalen, SKF 6314** (IR y OR), 1000 y 2000 rpm, primeros 20 s (5 ventanas por condición y clase).
- Regla de alarma del exp. 09 en T2 y T3 (línea base = primer 25 % de las ventanas sanas de cada condición). En T1 se
  informa sin calibrar (principal) y calibrada (línea base = los F0 de cada estudio y velocidad, primera repetición).

## Tareas y agentes (k = 1: un error + 5 sanos, como los exp. 10-13)
- **OR** (semillas 601-605), **IR** (611-615) y **rodillo** (B, 621-625).
  - Cada sorteo da un caso de esa avería de la reserva, de cualquier nivel, y 5 sanos de la reserva.
- Opus 5.5 en las tres tareas. Sonnet 5.5 en la de rodillo, la que exige la idea física nueva (la frecuencia de la jaula).
  20 sandboxes, como mucho 2 iteraciones, STOP.md permitido.
- Prompt fijo `PROMPT.md`, como el del exp. 11, con la situación ferroviaria; mismas construcciones prohibidas.
- Aislamiento: sandboxes en /tmp/wsp15, y el repositorio y los datos ocultos mientras trabajan los agentes.

## Rivales (los mismos 6 casos)
- Representación z: espectro de envolvente de la ventana (banda 2-15 kHz) en órdenes del eje de 0,2 a 12, paso 0,02.
- **Gradiente anclado:** logits de la red desplegada + W·z. Rejilla y valor por defecto como en el exp. 11; se informa
  también la mejor configuración mirando la prueba.
- **Regla de curtosis de libro:** donde la desplegada dice sana, curtosis en exceso de la banda 2-15 kHz > 1 → clase de la
  tarea.
- **Prototipo** sobre z y **CNN** sobre z (5 semillas), como en el exp. 13.
- Referencia: la red desplegada.

## Hipótesis (para cada tarea y LLM; media de 5 sorteos; IC por remuestreo pareado de sorteos)
- **H1.** En T1, sin calibrar, el acierto en la clase de la tarea sube al menos 30 puntos sobre la desplegada.
- **H2.** En T1, sin calibrar, la falsa alarma en sanos es como mucho del 10 %.
- **H3.** En T1, sin calibrar, la exactitud equilibrada sobre sanos y la clase de la tarea supera a cada rival (gradiente
  por defecto, curtosis, prototipo, CNN) con el IC por encima de 0.
- **H4.** En T2 y T3 (las que tengan esa clase), con la regla de alarma, el acierto en la clase de la tarea sube sobre la
  desplegada y la exactitud equilibrada supera a cada rival con el IC por encima de 0.
- Sin hipótesis, pero se informa siempre: el efecto sobre las otras clases (¿un error de OR arregla también IR?).
- Se publica todo, salga lo que salga.

## Prueba rápida
Tarea OR, Opus, semilla 601, una iteración, evaluada **solo en T1**. Criterio para seguir: acierto en OR ≥ 33 % y falsa
alarma en sanos ≤ 20 %, sin calibrar. Si no, se para y se documenta.

## Incidencias
1. **Límite de uso (3 dic 2026, ~22:50).** El límite de 5 horas de la cuenta cortó a la vez los 14 agentes de Opus de la
   primera iteración. Habían dejado un `iter1.py` a medias y ningún `REASONING_iter1.md`. Se hace lo mismo que en el
   exp. 11: lo que dejaron se guarda en `runs/_interrumpidos/` (no se evalúa), se vacían esos sandboxes y se relanzan con
   el mismo prompt. Los 5 de Sonnet terminaron antes del corte y se conservan.
2. **Prompt de la segunda iteración.** Para no repetir 20 veces el texto en la llamada, el prompt fijo de la iteración 2
   (el mismo `PROMPT.md`, generado por `harness15.py prompt ... 2`) se dejó en cada sandbox como `TASK_iter2.md`. Al
   agente se le dijo que lo leyera y lo siguiera. El contenido es idéntico.
3. **Segundo corte por límite de uso (4 dic 2026, ~00:30).** Cortó a la vez los 15 agentes de Opus de la iteración 2. Lo
   que dejaron (posterior a su `REASONING_iter1.md`) se guarda en `runs/_interrumpidos_iter2/` y se borra del sandbox.
   Se relanzan cuando se reinicie el límite. Los 5 de Sonnet terminaron: 2 escribieron `iter2.py` y 3 escribieron STOP.
   Mientras tanto se hace una **evaluación provisional** con la última iteración aceptada de cada sandbox, marcada como
   tal. No cambia nada de lo que ven los agentes.
