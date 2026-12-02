# Experimento 08: transferencia a máquinas nuevas, con las redes congeladas

Congelado antes de evaluar ninguna red en los datos nuevos.

## Pregunta
El resultado limpio de transferencia del exp. 06 se cumple en una máquina (HAUST-LDV). ¿Se repite en máquinas nuevas que
nadie de este proyecto ha usado antes?

## Qué se evalúa (nada se cambia)
- Las 5 redes finales del bucle automático del exp. 06 (una por sorteo), tal como están en `06_automated_loop/runs/`.
- v1, la red escrita a mano.
- Los mismos métodos por gradiente del exp. 06 (hand_ft, residual_only, CNN), entrenados con los 20 casos de cada sorteo y
  semillas 0-4, con el mismo código (`eval_06.py`).
- Mismas reglas que el exp. 06: línea base sana por condición (primer 25 % de las ventanas sanas, no se evalúa); regla común
  para redes que no se construyen o dan salidas no finitas (cuentan como "sana"); exactitud equilibrada sobre 4 clases
  (azar 25 %) y falsas alarmas; ventanas de 0,5 s a 48 kHz.

## Máquina limpia: T5, SUT-STEL (Zenodo 10.5281/zenodo.24643131, publicada el 29 de noviembre de 2026)
Grabada en julio de 2026, después de la fecha de corte del LLM. Rodamiento de bolas UCPH206 (UC206); la documentación
del conjunto da las frecuencias de avería a 60 rpm (BPFO 3,568; BPFI 5,432; BSF 4,622; FTF 0,396 Hz), que corresponden
exactamente a 9 bolas, d/D = 0,2071 (la geometría interna del 6206). Se usa (9 bolas, 0,375 in, 46/25,4 in).
Clases: N (sana), IR, B, OR, con averías hechas por láser. Se excluyen CF (jaula rota) y la avería combinada, que no
están entre las 4 clases. Se usan todos los ficheros de esas clases: 2 posiciones del rodamiento con avería (ME, OE),
5 pares (0-40 %), 3 velocidades (600, 900, 1200 rpm), 10 s a 25,6 kHz remuestreados a 48 kHz. Condición = posición ×
par × velocidad. Antes de fijar este protocolo solo se ha mirado la documentación y la cabecera de un fichero.

## Hipótesis (las del exp. 06)
- H1. El bucle (con línea base) supera al mejor método por gradiente.
- H3. v1 supera al mejor método por gradiente.
Se informa además por velocidad y por posición, de forma descriptiva.

## Prueba rápida y desviaciones
Antes de la ejecución completa se hace una prueba rápida (1 sorteo, solo par 0 %) para comprobar que el pipeline funciona.
Se publica la ejecución completa sea cual sea su resultado. Solo se admiten cambios para arreglar fallos que impidan
ejecutar; cada uno se registra aquí antes de la ejecución completa.

## Segunda máquina (si se puede descargar): MCC5-THU Motor, publicada antes de la fecha de corte
Se añadirá en un protocolo aparte, antes de evaluarla, y se etiquetará como no limpia respecto a la fecha de corte.
