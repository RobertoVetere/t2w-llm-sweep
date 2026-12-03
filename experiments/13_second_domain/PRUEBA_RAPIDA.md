# Exp. 13: resultado de la prueba rápida (3 dic 2026)

Solo MCC5. T1 = 1000 y 3000 rpm, ventanas a partir del segundo 45, sin calibrar (argmax). Una iteración, Opus, semilla 201.

| Red | Exactitud equilibrada (4 clases) | Sano | Barra rota | VU | SE |
|---|---|---|---|---|---|
| Red ciega (desplegada) | 0,57 | 0,50 | 0,00 | 1,00 | 0,78 |
| `current_v1.py` completa (física sola, sin datos) | 0,82 | 0,50 | 1,00 | 1,00 | 0,78 |
| Arreglo del LLM con un error (iter1) | 0,82 | 0,50 | 1,00 | 1,00 | 0,78 |

- Criterio preregistrado: barra rota ≥ 33 % (se cumple: 100 %) **y** falsa alarma en sanos ≤ 20 % (no se cumple: 50 %).
  Por protocolo, no se lanza el resto.
- La falsa alarma no la introduce el arreglo: ya está en la red desplegada. Son todas las ventanas sanas de 3000 rpm
  marcadas como SE. Con P = 1 y 50 Hz, la banda f + fr cae casi encima del armónico 2f, y el detector de SE de v1 lo lee
  como excentricidad. A 1000 rpm, sano 100 %.
- **Hallazgo 1:** la red escrita desde la física sin ningún dato (segundo intento) ya detecta la barra rota en el 100 % de
  las ventanas de velocidades que no vio, y el desequilibrio de tensión en el 100 %. Es el equivalente del exp. 01 en el
  segundo dominio.
- **Hallazgo 2:** en este dominio el escenario "red ciega a la barra rota + un error" no prueba nada nuevo. El LLM, con
  un solo caso, reescribe el detector de libro, y en T1 su arreglo y la v1 completa dan exactamente lo mismo. La barra
  rota tiene una firma de libro que el LLM conoce; el caso único no aporta información que la física no tuviera.
- Primer intento de v1 (rechazado), en T1 por si interesa: sano 7/24, barra rota 26/26, VU 25/25, SE 12/50.

---

# Prueba rápida de la parte B del protocolo v2 (3 dic 2026, tarde): tampoco cumple el criterio

El caso que llega es una falsa alarma real de v1 (ventana sana de 3000 rpm marcada como SE), más 5 sanas de 2000 rpm.
Opus, semilla 301, una iteración. Solo MCC5, T1, sin calibrar.

| Red | Exactitud equilibrada | Sano | Barra rota | VU | SE |
|---|---|---|---|---|---|
| v1 (desplegada) | 0,82 | 0,50 | 1,00 | 1,00 | 0,78 |
| Arreglo del LLM (iter1) | 0,71 | **0,83** | 1,00 | 1,00 | **0,00** |

- Criterio: falsa alarma ≤ 20 % (se cumple: 17 %) **y** ninguna avería baja más de 10 puntos (no se cumple: SE pasa de
  78 % a 0 %). Por protocolo, no se lanza el resto de B.
- El diagnóstico del LLM es correcto y está bien razonado: en un motor de 1 par de polos la línea de excentricidad
  f + fr = (2 - s)f cae encima del armónico 2f de la red cuando el deslizamiento es pequeño, y v1 leía ese armónico como
  excentricidad. Su arreglo deja de usar las líneas que no se pueden separar de un armónico de la red con la resolución
  de la ventana. El problema es que en MCC5, con ventanas de 4 s, eso ocurre en casi todas las ventanas, así que el
  detector de SE se queda sin información y deja de avisar. El propio agente lo anunció como contrapartida.
- Lectura: con este motor y estas ventanas, lo que v1 llamaba "detectar SE" a 3000 rpm era en buena parte leer 2f (también
  en los sanos). Arreglar la falsa alarma sin datos de excentricidad deja al descubierto que la firma no se puede separar.
- No se ha tocado ningún valor de LIMAN-C ni del WEG (solo `test_loaders13.py`: formas y recuentos).

---

# Prueba rápida de la parte C del protocolo v3 (3 dic 2026, tarde): **cumple el criterio, se lanza**

Motor WEG, un arranque con la barra rota + 5 sanos; Opus, semilla 401, una iteración. T3 = registros que no están en la
reserva (50 sanos, 80 de 10 mm), cargas 50-75 %, **sin calibrar**.

| Red | Barra rota detectada | Falsa alarma en sanos | Exactitud equilibrada |
|---|---|---|---|
| v1 (física sin datos) | 0 % | 100 % (todo SE) | 0,00 |
| Arreglo con un solo error (iter1) | **48 %** | **8 %** | **0,70** |

Criterio (barra rota ≥ 33 % y falsa alarma ≤ 30 %): se cumple. Alarma de barra rota del arreglo frente a la profundidad
(0 a 10 mm): 6, 15, 9, 10, 6, 4, 16, 12, 34, 42, 51 %: crece con la avería en los últimos milímetros, no es plana como
sería si hubiera aprendido la sesión de grabación.
