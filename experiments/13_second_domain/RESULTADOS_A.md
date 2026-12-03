# Exp. 13, protocolo v2, parte A: la red de física, sin datos y sin casos, en dos motores nuevos (3 dic 2026)

`eval13A.py` -> `resultsA.json`. Red: `current_v1.py` tal cual, escrita por un agente desde la física sin ver ningún dato.
Rival: CNN supervisada con las 365 ventanas de MCC5 (5 semillas). Regla de alarma del exp. 09 calibrada con la mitad de
las grabaciones sanas de cada motor (sin ningún dato de avería). IC del 95 % por remuestreo de grabaciones.

| Motor (prueba) | Red | Exactitud equilibrada (con regla) | Sanos bien | Barra rota detectada | AUC del margen BRB |
|---|---|---|---|---|---|
| LIMAN-C, cargas 60-100 (33 sanos, 71 barra rota) | **v1, física sin datos** | **1,00** [1,00; 1,00] | 33/33 | 71/71 | 1,00 |
| | CNN con todo MCC5 | 0,45 | 81 % | 10 % | 0,39 |
| LIMAN-C, todas las cargas | v1 | 0,92 [0,89; 0,95] | 100 % | 85 % | 0,99 |
| | CNN | 0,49 | 85 % | 13 % | 0,47 |
| WEG, cargas 50-75 % (50 sanos, 99 a 10 mm) | v1 | 0,36 [0,30; 0,42] | 72 % | **0 %** | 0,94 |
| | CNN | 0,50 | 92 % | 9 % | 0,52 |

## Hipótesis
- **HA1 (LIMAN-C ≥ 0,70): se cumple.** 1,00, sin un solo fallo.
- **HA2 (WEG ≥ 0,70): no se cumple.** 0,36.
- **HA3 (v1 mejor que la CNN): se cumple en LIMAN-C** (diferencia +0,55, IC [0,50; 0,61]) **y no en WEG** (-0,15, IC
  [-0,22; -0,07]).

## Lectura
- **LIMAN-C:** una red escrita desde la física sin ningún dato reconoce la barra rota de un motor de otro fabricante
  (1,5 kW, 2 pares de polos, red de 50 Hz; el de desarrollo era de 1 par con variador) sin un solo error, en cuanto se le
  calibra el umbral con grabaciones sanas de ese motor. La CNN entrenada con todos los datos de MCC5 no transfiere (azar).
- **Sin calibrar, v1 da falsa alarma en LIMAN-C** (31 de 33 sanos como barra rota): el umbral de libro de -45 dB es bajo
  para este motor. Pero el orden es perfecto (AUC 1,00): la física da la firma correcta y solo falta el nivel, que se saca
  de datos sanos.
- **Salvedad seria en LIMAN-C:** el motor del grupo de rodamiento (G3) también salta como barra rota en el 80 % de sus
  grabaciones. Como cada clase es un motor distinto (lo dicen los autores), no se puede saber si v1 detecta la barra rota
  o distingue motores "limpios" de "sucios": las averías de rodamiento también modulan la corriente cerca de la
  fundamental. El motor del cortocircuito (G4) nunca salta como barra rota.
- **WEG: falla, y se ve por qué.** El arranque largo obliga a ventanas de 1 s; con ellas las bandas de barra rota quedan
  por debajo de la resolución que v1 exige, y v1 está escrita para abstenerse en ese caso. Al mismo tiempo el detector de
  excentricidad salta en todos los registros sin calibrar: es **el mismo error de la parte B** (motor de 1 par de polos,
  la línea de excentricidad cae sobre 2f). Aun así, el margen de barra rota ordena bien (AUC 0,94): la información está,
  pero las reglas de decisión de v1 no la usan con ventanas tan cortas.
- No se ha cambiado nada tras ver estos números.
