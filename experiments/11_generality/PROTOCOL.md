# Experimento 11: ¿se sostiene el resultado del caso único? Otras averías, otro LLM, rivales más fuertes

Congelado antes de crear ningún sandbox salvo el de la prueba rápida, y antes de lanzar ningún agente.

## Objeciones que este experimento quiere cerrar
1. "Solo funciona con bolas" → dos averías nuevas más: pista interior (IR) y pista exterior (OR).
2. "Es un solo LLM" → todo se repite con un segundo modelo, Claude Sonnet 5.5, además de Claude Opus 5.5. Mismo
   fabricante: es un límite que se declara.
3. "El gradiente era un hombre de paja" → nuevo rival por gradiente **anclado** a la red desplegada (no puede romper lo que
   ya sabe mientras no aprenda nada) y una rejilla de 18 configuraciones; se informa la configuración por defecto, fijada
   ahora, y además la mejor de la rejilla elegida **mirando los resultados de prueba** (ventaja máxima para el gradiente).
4. "El LLM solo reinventa la curtosis de libro" → la regla de libro como rival, fijada ahora.
5. "Cinco sorteos pueden ser suerte" → intervalos de confianza del 95 % por remuestreo de sorteos (pareados: mismos casos).
6. "Los agentes pudieron mirar los datos de prueba" → sandboxes fuera del repositorio (/tmp/wsp11), y mientras trabajan
   los agentes el repositorio y los datos se renombran a una ruta oculta. Es un aislamiento de buena fe, no criptográfico.

## Tareas (k = 1: una ventana fallada + 5 sanas, como en el exp. 10)
- **IR:** la red desplegada es v1 sin detector de pista interior (`blind_IR.py`, generada por `make_blind.py`: se borra la
  plantilla IR del código y su logit queda constante). Llega una ventana IR que no detecta. Semillas 111-115.
- **OR:** igual, sin detector de pista exterior (`blind_OR.py`). Semillas 131-135.
- **B:** la tarea del exp. 10 (v1 original, ciega en la práctica a las bolas), mismas semillas 101-105 y mismos casos.
  Con Opus se reutilizan las redes del exp. 10; con Sonnet se generan ahora.
Cada sandbox recibe solo: los 6 casos, el código de la red desplegada y su informe de fallos. Mismo prompt fijo y mismas
reglas que en los exp. 06 y 10 (PROMPT.md), cambiando solo la descripción de la red y de los casos. Como mucho 2 iteraciones.
Opus: agente por defecto de la sesión; Sonnet: agente con el modelo `sonnet`. 25 sandboxes nuevos.

## Rivales (reciben exactamente los mismos 6 casos)
- **Gradiente anclado:** logits = logits de la red desplegada + W·z, con z el espectro de envolvente de v1 aplanado
  (2980 valores) y W inicializado a cero; Adam, entropía cruzada sobre los 6 casos. Rejilla: lr {1e-3, 1e-2, 1e-1} ×
  pasos {100, 300, 1000} × weight decay {0, 1e-2}. Por defecto: lr 1e-2, 300 pasos, wd 1e-2.
- **Regla de curtosis de libro:** donde la red desplegada dice "sana", si la curtosis en exceso de alguna banda de su banco
  de filtros pasa de 1 (curtosis 4, regla práctica habitual), se asigna la clase nueva.
- **Parche de prototipo** (exp. 10) y **CNN** (5 semillas), como en el exp. 10. En la tarea B, también el ajuste por
  gradiente del exp. 10 (hand_ft), para continuidad. (hand_ft no se usa en IR/OR porque parte de la v1 completa, que ya
  sabe detectar IR y OR.)
- Referencias, no rivales: la red desplegada y la v1 completa.

## Evaluación
T1 (prueba limpia de CWRU, sin calibrar) y T2-T6 con la regla de alarma del exp. 09, como en el exp. 10.

## Hipótesis (para cada tarea IR, OR, B y cada LLM; 6 combinaciones)
- H1. En T1 el acierto en la clase nueva sube al menos 20 puntos sobre la red desplegada (media de sorteos).
- H2. En T1 el acierto medio de las otras tres clases no baja más de 5 puntos respecto a la red desplegada.
- H3. En T1 la exactitud equilibrada del LLM supera a cada rival (gradiente anclado por defecto, regla de curtosis,
  prototipo, CNN), con el IC 95 % de la diferencia por encima de 0.
- H4. Lo mismo para la media de T2-T6 con la regla de alarma.
Se informa también frente al gradiente anclado con la mejor configuración elegida mirando la prueba, sin hipótesis.
Se publica todo, salga lo que salga.

## Prueba rápida
Un sandbox (IR, Opus, semilla 111), una iteración, con el aislamiento activo, y la evaluación en T1 de ese sorteo.
Si el pipeline funciona se lanza el resto; el resultado de la prueba se incluye.

## Incidencia: interrupción por límite de uso (2 dic, hacia las 15:50)
Tras la prueba rápida se corrigió un fallo de la evaluación (difusión de la escala de la línea base en la CNN; una línea,
sin efecto en ningún agente). Con la primera tanda de agentes en marcha, la sesión se cortó por límite de uso. 10 agentes
habían terminado su primera iteración (iter1.py y REASONING_iter1.md escritos): IR-opus 111-113, IR-sonnet 111-115,
OR-opus 131 y 133; se conservan tal cual. Los otros 15 (IR-opus 114-115, OR-opus 132/134/135, OR-sonnet 131-135,
B-sonnet 101-105) quedaron cortados o sin empezar: se borró todo lo que habían escrito y se repiten desde cero con los
mismos casos, el mismo prompt y el mismo aislamiento. Nada se evaluó entre medias salvo la prueba rápida.

## Incidencia en la evaluación (no cambia ninguna cifra)
La evaluación de T4-T6 falló al calcular la regla de curtosis en WUST: construía una red auxiliar solo para usar su banco
de filtros, y con la geometría de 13 rodillos esa construcción falla (el mismo fallo que en el exp. 06). El banco de filtros
no depende de la geometría, así que se construye con la de CWRU. T1-T3 ya estaban evaluadas y no cambian.
