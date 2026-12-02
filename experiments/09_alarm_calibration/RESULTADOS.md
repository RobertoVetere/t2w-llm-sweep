# Experimento 09: resultados

**Exploratorio** (ver [PROTOCOL.md](PROTOCOL.md)). Ninguna red cambia; solo el umbral de alarma, fijado con la línea base
sana de cada condición (percentil 95 del margen de avería), igual para todos los métodos. Exactitud equilibrada
(azar 25 %), media ± desviación sobre los 5 sorteos; FA = falsas alarmas en las ventanas sanas evaluadas.

| Máquina | Bucle, sin regla | FA | Bucle, con regla | FA | Mejor gradiente, sin regla | FA | Mejor gradiente, con regla | FA |
|---|---|---|---|---|---|---|---|---|
| HAUST-LDV | 91,8 ± 9,5 | 24 % | **93,1 ± 6,8** | 4 % | 77,5 ± 1,8 | 88 % | 90,4 ± 6,2 (ajuste) | 3 % |
| HS Aalen | 53,3 ± 16,1 | 54 % | **61,3 ± 15,4** | 9 % | 49,5 ± 5,5 | 46 % | 59,9 ± 3,2 (CNN) | 8 % |
| WUST | 36,5 ± 1,6 | 48 % | **39,2 ± 2,8** | 6 % | 35,0 ± 0,9 | 53 % | 37,9 ± 0,6 (ajuste) | 9 % |
| SUT-STEL | 53,4 ± 10,2 | 67 % | **61,7 ± 9,9** | 15 % | 46,9 ± 6,0 | 91 % | 53,8 ± 3,7 (ajuste) | 24 % |
| MCC5-THU (no limpia) | 67,0 ± 4,4 | 48 % | **68,6 ± 5,1** | 4 % | 45,3 ± 2,6 | 4 % | 44,2 ± 2,7 (ajuste) | 1 % |

Sin la regla, las cifras reproducen las de los exp. 06 y 08. v1 con la regla: 78,4 (HAUST; sin ella 93,9), 56,5, 32,7,
47,5 y 32,6.

## Respuestas a las preguntas fijadas antes
- **C1. ¿Las falsas alarmas del bucle bajan del 15 % de media? Sí:** del 48 % al 7,6 % de media (4-15 % por máquina).
- **C2. ¿En cuántas máquinas el bucle supera al mejor gradiente con la regla? En las cinco, pero con ventaja clara solo en
  una:** MCC5 (+24 puntos), que no es limpia. En SUT-STEL la ventaja (+7,9) queda dentro de la variación entre sorteos, y
  en HAUST (+2,7), Aalen (+1,4) y WUST (+1,3) es mínima.
- **C3. ¿La regla le cuesta al bucle más de 5 puntos en HAUST? No:** le suma 1,3.

## Qué significa
1. **La regla arregla las falsas alarmas de todos los métodos** y sube la exactitud de casi todos. Es barata y no
   necesita etiquetas: solo una grabación de la máquina sana, que ya se usaba.
2. **Cambia la lectura de HAUST-LDV.** Sin la regla, lo escrito por el LLM ganaba al gradiente por 14 puntos. Con la regla, el
   ajuste por gradiente sube de 77,5 a 90,4 y la diferencia se queda en 2,7. Buena parte de lo que parecía "el gradiente no
   transfiere" era un umbral de alarma mal puesto, no un conocimiento que no viaja.
3. **Lo que sí se mantiene:** con la regla, el bucle no queda por debajo del gradiente en ninguna de las cinco máquinas, con
   la mejor media en todas, y queda muy por delante en MCC5, donde el gradiente casi nunca da alarma aunque haya avería.
4. **A v1 la regla le sienta mal en HAUST** (93,9 → 78,4): allí su umbral original ya era bueno, y el percentil 95 lo sube
   de más. Una regla general no es óptima para todas las redes.

Reproducir: `python eval_09.py` (unos 35 min en 4 CPU; `T2W_QUICK=1` para la prueba rápida).
