# Experimento 07: sensibilidad en WUST a la geometría y a la duración de las ventanas

Congelado antes de ejecutar ninguna de las variantes nuevas.

## Por qué, y qué NO es
En el exp. 06, HS Aalen y WUST salieron flojas para todos los métodos. Dos causas posibles que se pueden comprobar:
1. **Geometría.** Para HS Aalen se confirmó en dos fuentes independientes (tabla de frecuencias de rodamientos y catálogo
   Timken: SKF 6314 = 8 bolas de 1 in, diámetro primitivo 4,33 in) que la geometría usada era la correcta, así que no se
   repite. Para WUST, la documentación da 13 rodillos pero no los diámetros, y las fuentes de catálogo discrepan: usamos
   rodillo 6 mm y primitivo 40 mm; un FAG NJ205ECP de 13 rodillos tiene rodillo 7,5 mm y primitivo 38,5 mm. La diferencia
   mueve las frecuencias de avería un 4-6 %, más que la tolerancia de las redes.
2. **Ventanas cortas.** WUST va de 300 a 1200 rpm: 0,5 s son 2,5-10 vueltas del eje, frente a unas 15 en CWRU.

**WUST ya se evaluó en el exp. 06.** Esto es un análisis de sensibilidad sobre una máquina ya vista, no una prueba limpia.
Ninguna red se modifica. Se piden además a los autores de WUST los diámetros exactos del rodamiento.

## Variantes (todas con los 5 sorteos, las 5 redes finales del bucle, v1 y los mismos métodos por gradiente del exp. 06)
- **V0**: como el exp. 06 (rodillo 6 mm, primitivo 40 mm; ventanas de 0,5 s; primeros 20 s). Debe reproducir el exp. 06.
- **V1**: geometría FAG NJ205ECP (13 rodillos, 7,5 mm, primitivo 38,5 mm); ventanas de 0,5 s; primeros 20 s.
- **V2**: geometría de V0 con **ventanas largas por cambio de escala temporal**: para cada velocidad r se toma
  k = max(1, redondeo(1800 / r)) [ver desviaciones al final: regla final k = parte entera de 1500/r]. La señal se remuestrea a
  48 000 / k Hz, se cortan ventanas de 24 000 muestras (k × 0,5 s) y se pasan a las redes con velocidad r × k. Las
  frecuencias de avería en órdenes del eje no cambian; las resonancias aparecen k veces más arriba. Primeros 40 s.
- **V3**: geometría de V1 con las ventanas largas de V2.
Mismas reglas que el exp. 06: línea base sana por condición (primer 25 % de las ventanas sanas, no se evalúa),
regla común para redes que fallan, exactitud equilibrada (azar 25 %) y falsas alarmas. Se informa también por velocidad.

## Preguntas (decididas ahora; se publica todo)
- E1. ¿Las ventanas largas (V2 frente a V0) suben las redes del bucle más de 10 puntos?
- E2. ¿La geometría alternativa (V1 frente a V0) cambia el resultado más de 5 puntos?
- E3. ¿Cambia el orden entre lo escrito por el LLM y el gradiente en alguna variante?

## Desviación (registrada tras la prueba rápida y antes de la ejecución completa)
La prueba rápida (1 sorteo, 1 semilla, 8 s) falló en V2: con k = redondeo(1800/r), 1200 rpm pasa a 2400 rpm, y a esa
velocidad la cabeza por gradiente (hand_ft) no encuentra los armónicos de avería dentro de su espectro. Cambio: **k = parte
entera de 1800/r** (300 -> 6; 450 -> 4; 600 -> 3; 750 y 900 -> 2; 1200 -> 1). Así ninguna velocidad pasa de 1800 rpm,
dentro del rango de CWRU, y 1200 rpm se queda con ventanas de 0,5 s (10 vueltas). En la prueba rápida, V0 y V1 dieron
37,4 / 36,3 (bucle), 34,9 / 33,9 (hand_ft), 23,6 / 23,6 (CNN) y 32,7 / 31,0 (v1), del mismo orden que el exp. 06.

## Segunda desviación (prueba rápida, antes de la ejecución completa)
Con k = parte entera de 1800/r la prueba volvió a fallar: la rejilla de frecuencias de HandNet llega a 600 Hz, y a 1800 rpm el
tercer armónico de BPFI de un rodamiento de 13 rodillos (673 Hz) queda fuera. Regla final: **k = parte entera de 1500/r**
(300 -> 5, ventanas de 2,5 s; 450 -> 3, 1,5 s; 600 y 750 -> 2, 1 s; 900 y 1200 -> 1, 0,5 s). Se comprobó antes de ejecutar
que todas las velocidades resultantes caben en la rejilla con las dos geometrías.
