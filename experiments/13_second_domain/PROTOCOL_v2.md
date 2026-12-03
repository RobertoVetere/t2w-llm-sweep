# Experimento 13, versión 2 del protocolo (3 dic 2026)

Escrito y subido **antes de leer ningún valor de LIMAN-C ni del motor WEG** y antes de lanzar ningún agente de esta
versión. Sustituye a los pasos 2 en adelante de `PROTOCOL.md`, que se dejó de ejecutar tras la prueba rápida
(`PRUEBA_RAPIDA.md`). Todo lo demás de `PROTOCOL.md` sigue valiendo: datos, remuestreo a 3200 Hz, ventanas, separación
línea base/prueba, metadatos de máquina, aislamiento, reglas del agente y regla de alarma del exp. 09.

## Por qué cambia
La prueba rápida mostró dos cosas: (1) la red escrita desde la física sin datos (`current_v1.py`) ya detecta la barra
rota y el desequilibrio en MCC5; (2) quitarle la barra rota y devolvérsela con un caso no prueba nada, porque el LLM
reescribe el detector de libro. En cambio, v1 tiene un **error real de su física**: con P = 1 a 50 Hz la banda f + fr cae
casi en 2f y el detector de excentricidad marca como SE las ventanas sanas de 3000 rpm. Ese es el error que interesa.

## Parte A: la red de física, sin datos y sin casos, en motores de otros fabricantes
`current_v1.py` tal cual (congelada, la misma de la prueba rápida), con solo los metadatos de cada máquina.
- **Rival basado en datos:** CNN supervisada con **todo MCC5** (todas las ventanas de las 4 clases, las tres velocidades),
  sobre la representación z de `PROTOCOL.md`, misma arquitectura, 5 semillas, 1000 pasos. Es lo que haría alguien con
  los datos de su banco de pruebas y sin física.
- Métrica: exactitud equilibrada sano/barra rota como en `PROTOCOL.md`, con la regla de alarma (principal) y sin
  calibrar (secundaria); AUC del margen BRB - sano. IC del 95 % por remuestreo de grabaciones (10 000 veces).
- **HA1.** LIMAN-C (cargas 60-100), con la regla de alarma: exactitud equilibrada de v1 ≥ 0,70 (límite inferior del IC).
- **HA2.** Lo mismo en WEG (cargas 50-75 %, sano frente a 10 mm).
- **HA3.** En cada una, v1 supera a la CNN supervisada con MCC5 (IC de la diferencia por encima de 0; la CNN se promedia
  sobre sus 5 semillas).
- Sin hipótesis: alarma de BRB en G3/G4 de LIMAN-C, curva frente a la profundidad en WEG, carga 0.

## Parte B: arreglar un error real de la red con un solo caso
- **Red desplegada:** `current_v1.py` completa.
- **El error que llega:** una ventana sana de MCC5 a 3000 rpm que v1 marca como fallo (de la mitad de línea base: ventanas
  que terminan antes del segundo 45, así que no está en la prueba), con la etiqueta "sana" del operario, más 5 ventanas
  sanas de 2000 rpm que v1 ya clasifica bien. Semillas 301-305. Ningún ejemplo de barra rota, VU ni SE: su detección se
  tiene que conservar razonando.
- Agentes: el mismo `PROMPT.md` con la situación adaptada (la red tiene sus 4 detectores y ha dado una falsa alarma),
  mismas reglas y construcciones prohibidas, como mucho 2 iteraciones, STOP.md permitido. Claude Opus 5.5 y Claude Sonnet
  5.5, mismos casos por semilla: 10 sandboxes. Aislamiento como en `PROTOCOL.md`.
- **Rivales (mismos 6 casos):**
  - **Subir el umbral** (lo que haría un ingeniero sin LLM): se sube el umbral del detector que ha saltado justo lo
    necesario para que el caso erróneo quede sano, con 1 dB de margen. Se implementa restando al logit de esa clase su
    valor en el caso erróneo más el margen expresado en unidades del logit de v1.
  - **Gradiente anclado** (como en el exp. 11, sobre z): logits = logits de v1 + W·z; rejilla y valor por defecto
    iguales; se informa también la mejor configuración elegida mirando la prueba.
  - Referencia: v1 sin tocar. (La CNN y el prototipo no tienen sentido aquí: los 6 casos son de una sola clase.)
- **Evaluación sin calibrar como principal**: el arreglo tiene que servir sin pedir datos sanos de la máquina nueva; la
  regla de alarma del exp. 09 se informa como secundaria.
  - T1 = MCC5 a 1000 y 3000 rpm (prueba de `PROTOCOL.md`), 4 clases.
  - T2 = LIMAN-C, cargas 60-100: falsa alarma en sanos (G2 de prueba) y acierto en barra rota (G1).
  - T3 = WEG, cargas 50-75 %: falsa alarma en sanos de prueba y acierto en 10 mm. WEG también es de 1 par de polos, así
    que el mismo error de la física puede aparecer allí: es la prueba de si un arreglo hecho en un motor sirve en otro.
- Hipótesis (para cada LLM, media de sorteos; IC por remuestreo pareado de los 5 sorteos):
  - **HB1.** En T1 la falsa alarma en sanos baja al menos 25 puntos respecto a v1.
  - **HB2.** En T1 el acierto medio en barra rota, VU y SE no baja más de 5 puntos respecto a v1.
  - **HB3.** En T1 la exactitud equilibrada del LLM supera a cada rival (subir el umbral, gradiente anclado por defecto)
    con el IC por encima de 0.
  - **HB4.** En T2 y en T3 (cada uno), la exactitud equilibrada sano/barra rota del LLM no queda por debajo de la de v1
    (límite inferior del IC de la diferencia por encima de -0,02), y la falsa alarma en sanos no sube.
  - **HB5.** En T3 (mismo número de pares de polos que el error), si v1 da falsa alarma en más del 10 % de los sanos, el
    arreglo la reduce (IC de la diferencia por debajo de 0).
- Se publica todo, salga lo que salga.

## Orden y prueba rápida
1. `test_loaders13.py`: formas, huecos y recuentos de LIMAN-C y WEG, sin espectros ni puntuaciones.
2. Prueba rápida de B: Opus, semilla 301, una iteración, evaluada **solo en T1**. Criterio para seguir: falsa alarma en
   sanos ≤ 20 % y acierto en barra rota, VU y SE sin bajar más de 10 puntos respecto a v1. Si no, se para y se documenta.
3. Resto de B (9 sandboxes más y segundas iteraciones).
4. Evaluación completa de A y B en T1-T3, en un solo paso.
