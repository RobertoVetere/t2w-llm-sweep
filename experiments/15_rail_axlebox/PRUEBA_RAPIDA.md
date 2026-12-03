# Exp. 15: prueba rápida (3 dic 2026). **Cumple el criterio: se lanza el resto**

Tarea OR, Opus 5.5, semilla 601, una iteración. T1 = banco ferroviario del CITEF-UPM, todo lo que no está en la reserva
de casos (otras sesiones, cargas y velocidades: 200, 350 y 500 rpm). Sin calibrar.

| | Sanos con falsa alarma | OR | IR | Rodillo | OR + rodillo combinado |
|---|---|---|---|---|---|
| Red desplegada (v1) | 0 % | 0 % | 0 % | 0 % | 0 % |
| **Arreglo con un solo error de OR** | **5,4 %** | **100 %** | **100 %** | 14 % | **100 %** |

- Criterio: OR ≥ 33 % y falsa alarma ≤ 20 %. Se cumple.
- **Con un solo caso de pista exterior, la red arregla también la pista interior** (100 %, sin haber visto ninguna). El
  agente diagnosticó la causa general: trozos de 0,5 s demasiado cortos para un eje lento, y una normalización que
  hundía las líneas de avería. Lo arregló para todas las clases a la vez.
- **Los rodillos siguen sin verse** (14 %). Es lo esperado: su firma en este banco está en la frecuencia de la jaula, no en
  la del rodillo.
