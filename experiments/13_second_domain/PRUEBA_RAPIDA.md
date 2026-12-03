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
