# Exp. 13, paso 0: viabilidad del segundo dominio (solo MCC5)

`feasibility.py` -> `feasibility.json`. Fichero de par 0-40 Nm de cada avería a 1000, 2000 y 3000 rpm; tramos de 8 s con el
par por encima del 80 % de su máximo. Niveles en dB respecto a la fundamental de la corriente de la fase A.

**Discrepancia con la documentación:** el artículo del conjunto dice 2 pares de polos, pero la fundamental de la corriente
está justo por encima de la frecuencia de giro (33,4 Hz con 32,7 Hz de giro, deslizamiento 1,9 %): el motor se comporta
como de 1 par de polos. Se usa P = 1. Con P = 1, f - fr cae casi en 0 Hz y f + fr casi en 2f.

| Avería | Firma de libro | Resultado |
|---|---|---|
| Barra rota | bandas a (1 ± 2s)f | **Se ve**: -35 a -37 dB frente a -46 a -48 dB en el sano, a las tres velocidades |
| Desequilibrio de tensión (4 %) | secuencia inversa I2/I1 | **Se ve**: 17-26 % frente a 0,1-0,3 % |
| Excentricidad estática (25 y 50 %) | banda a f + fr; secuencia inversa | **Se ve** a 2000 y 3000 rpm (+9 a +12 dB; I2/I1 ~0,7 % frente a ~0,2 %); débil a 1000 rpm |
| Cortocircuito en el devanado (5 y 10 %) | secuencia inversa | No se ve con esta medida |
| Excentricidad dinámica, eje doblado | bandas a f ± fr | No se ven |

**Salvedad:** el nivel de las bandas de barra rota varía entre ficheros de clases sin barra rota (de -46 dB en el sano a
-61 dB en el eje doblado). Parece que cada avería se montó con un rotor o un montaje distinto, como en LIMAN-C: clase y
montaje pueden confundirse. La barra rota sigue siendo la más alta de todas.

## Consecuencia para el diseño
El dominio es viable para sano, barra rota, desequilibrio de tensión y excentricidad estática. La barra rota es además
la avería que comparten MCC5 y las dos máquinas limpias (LIMAN-C y el motor WEG con la barra perforada), así que el
escenario natural es el del exp. 11: **una red escrita desde la física que no ve la barra rota, llega un solo error de
barra rota en MCC5, el LLM la arregla razonando, y el arreglo se prueba en LIMAN-C y en el motor WEG.** Las averías que
no se ven con las firmas de libro (devanado, excentricidad dinámica, eje doblado) se dejan fuera del escenario principal.
