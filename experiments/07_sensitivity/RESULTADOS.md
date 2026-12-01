# Experimento 07: resultados

**Análisis de sensibilidad exploratorio sobre una máquina ya evaluada (WUST).** Protocolo y desviaciones en
[PROTOCOL.md](PROTOCOL.md). Ninguna red se ha cambiado. Exactitud equilibrada sobre las ventanas de evaluación (azar = 25 %);
bucle = media ± desviación sobre los 5 sorteos; gradiente = media sobre 5 sorteos × 5 semillas.

| Variante | Geometría | Ventanas | Bucle (LLM) | hand_ft | CNN | v1 |
|---|---|---|---|---|---|---|
| V0 (= exp. 06) | rodillo 6 mm, primitivo 40 mm | 0,5 s | 36,5 ± 1,6 | 35,0 | 23,6 | 32,7 |
| V1 | FAG 7,5 / 38,5 mm | 0,5 s | 35,2 ± 3,1 | 33,3 | 23,6 | 31,0 |
| V2 | 6 / 40 mm | largas (hasta 2,5 s) | **39,8 ± 3,7** | 36,3 | 24,3 | 33,3 |
| V3 | FAG 7,5 / 38,5 mm | largas | 37,9 ± 4,4 | 33,3 | 24,3 | 29,4 |

V0 reproduce el exp. 06 cifra a cifra.

**Por velocidad (bucle, V0 → V2):** 300 rpm 30,1 → 30,4; 450 32,9 → 35,9; 600 34,5 → 36,3; 750 35,6 → 36,8; 900 43,0 → 42,6;
1200 42,9 → 43,2.

**Por clase (bucle, V2):** sana 56,8 % (falsas alarmas 43,2 %), pista interior 5,1 %, rodillo 54,3 %, pista exterior 42,8 %.

## Respuestas a las preguntas fijadas antes
- **E1. ¿Las ventanas largas suben el bucle más de 10 puntos? No.** Suben 3,3 puntos (36,5 → 39,8). Tampoco ayudan a 300 rpm
  (30,1 → 30,4), donde la ventana pasa de 2,5 a 12,5 vueltas.
- **E2. ¿La geometría alternativa cambia el resultado más de 5 puntos? No.** Con la geometría FAG todo baja algo (−1,3 en
  el bucle, −1,7 en hand_ft, −1,7 en v1), así que no hay indicio de que la de catálogo fuese la causa.
- **E3. ¿Cambia el orden entre LLM y gradiente? No.** En las cuatro variantes el bucle queda por encima del ajuste por
  gradiente, por 1,5 a 4,6 puntos, siempre dentro de una desviación de los sorteos o poco más.

## Qué significa
Ni la geometría ni la duración de las ventanas explican el fallo en WUST. Aun a 900-1200 rpm, donde una ventana de 0,5 s ya
cubre 7,5-10 vueltas, ningún método pasa del 43 %. El fallo más claro es la pista interior (5 %), que casi nunca se reconoce, y
hay muchas falsas alarmas. Lo más probable es que la forma en que una avería se ve en el espectro de envolvente de CWRU (bolas,
carga radial, 1730-1797 rpm) no se parezca a la de estos rodamientos de rodillos cilíndricos a baja velocidad. Esa es física
que ninguna de las redes modela, ni las escritas ni las entrenadas. Es una conclusión exploratoria, sobre una máquina ya vista.

Fallos de construcción (regla común del exp. 06): la red del sorteo 1 no se construye a 300 y 450 rpm y la del sorteo 4 da
salidas no finitas a 300 rpm, en las mismas condiciones que en el exp. 06.

Reproducir: `python eval_07.py` (≈ 40 min en 4 CPU; `T2W_QUICK=1` para la prueba rápida).
