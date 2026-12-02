# Experimento 10: arreglar el detector con UN solo caso

Congelado antes de crear ningún sandbox ni lanzar ningún agente.

## Escenario
v1 está desplegada y es ciega a las averías de bola. Llega **un** error: una ventana de bola que v1 no clasificó como
bola. Además, el operador tiene ventanas de la máquina funcionando sana, que en cualquier planta salen gratis.
Cada método recibe exactamente lo mismo: **k ventanas de bola mal clasificadas por v1 + 5 ventanas sanas**, de la zona
de feedback de CWRU (1730 y 1750 rpm), con k = 1 (escenario principal) y k = 3 (curva). No reciben ejemplos de pista
interior ni exterior: lo que v1 ya hacía bien lo tienen que conservar por su cuenta.

## Sorteos
5 sorteos por k. Semillas 101-105 (k = 1) y 301-305 (k = 3): `numpy.random.default_rng(semilla)` elige k ventanas entre
las de bola que v1 falla en la zona de feedback y 5 entre las sanas de esa zona.

## Métodos
- **Bucle LLM:** el arnés del exp. 06 sin cambios de reglas (agente nuevo por iteración, prompt fijo, comprobación de
  construcciones prohibidas por código, como mucho 2 iteraciones, STOP.md permitido, sin el nivel de vibración en el
  informe). El prompt es el del exp. 06 cambiando solo la descripción de los casos que llegan (PROMPT.md de esta carpeta).
- **Ajuste por gradiente** (hand_ft: v1 ajustada con Adam) y **CNN**, con los k + 5 casos, semillas 0-4, el mismo código.
- **Parche de prototipo** (clásico de un solo ejemplo): se guardan la media de las ventanas de bola y la de las sanas en
  el espacio de características de v1; donde v1 dice "sana", la ventana pasa a "bola" si se parece más (coseno) al
  prototipo de bola que al sano. Las demás decisiones de v1 no se tocan.
- v1 como referencia.

## Evaluación
- **T1, prueba limpia de CWRU** (12 kHz, 1772 y 1797 rpm; la del exp. 06): exactitud equilibrada, acierto en bola y
  acierto en las demás clases (para ver qué se rompe). Sin línea base ni calibración, como en el exp. 06.
- **T2-T6** (HAUST-LDV, HS Aalen, WUST, SUT-STEL, MCC5-THU), con las reglas del exp. 06/08 y la regla de alarma del exp. 09,
  sin y con ella; la principal es con la regla.

## Hipótesis (k = 1)
- D1. El bucle sube el acierto en bola en T1 al menos 20 puntos sobre v1 (media de los 5 sorteos).
- D2. El bucle no empeora la exactitud equilibrada de v1 en T1.
- D3. El bucle supera al ajuste por gradiente en T1 por más de la desviación entre sorteos del bucle.
- D4. Con la regla de alarma, la media del bucle en T2-T6 es mayor que la del ajuste por gradiente.
Con k = 3 se informa lo mismo, de forma descriptiva. Se publica todo, salga lo que salga.

## Prueba rápida
Un sorteo con k = 1 y una iteración, de punta a punta (sandbox, agente, comprobación, evaluación en T1). Se lanza el resto
solo si el pipeline funciona; su resultado se incluye en el análisis.

## Incidencia (no afecta a ninguna cifra)
La evaluación completa se quedó sin memoria al cargar WUST, después de guardar T1-T3 (`results_T1_T2_T3.json`).
Se bajó el tamaño de lote de las redes escritas (256 -> 32; una red hace copias de cada ventana) y se evaluaron
T4-T6 en una segunda ejecución con el mismo código y los mismos modelos (semillas fijas).
