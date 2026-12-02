# Experimento 08: resultados

Redes congeladas del exp. 06, sin tocar nada. Protocolo en [PROTOCOL.md](PROTOCOL.md). Exactitud equilibrada (azar 25 %);
bucle = media ± desviación sobre los 5 sorteos; gradiente = media sobre 5 sorteos × 5 semillas. FA = falsas alarmas
(ventanas sanas marcadas como avería).

| Máquina | Bucle (LLM) | FA | Ajuste por gradiente | FA | CNN (línea base) | v1 | FA v1 | H1 | H3 |
|---|---|---|---|---|---|---|---|---|---|
| **T5 SUT-STEL** (limpia, 29 nov 2026) | **53,4 ± 10,2** | 67 % | 46,9 ± 6,0 | 91 % | 27,1 | 45,4 | 57 % | sí | no |
| T6 MCC5-THU Motor (no limpia: antes de la fecha de corte) | **67,0 ± 4,4** | 48 % | 45,3 ± 2,6 | 4 % | 21,9 | 32,6 | 0 % | sí | no |

**Por clase (bucle):** SUT-STEL: sana 33 %, IR 76 %, bola 5 %, OR 100 %. MCC5: sana 52 %, IR 97 %, bola 41 %, OR 78 %.
**Por clase (gradiente):** SUT-STEL: sana 9 %, IR 41 %, bola 41 %, OR 97 %. MCC5: sana 96 %, IR 65 %, bola 8 %, OR 12 %.
**Por velocidad (bucle):** SUT-STEL 600 / 900 / 1200 rpm: 52,0 / 51,0 / 57,1. MCC5 1000 / 2000 rpm: 70,8 / 63,2.
Ninguna red falló al construirse.

## Lectura
- **H1 se cumple en las dos; H3 no.** Lo que escribió el LLM queda por encima del mejor método por gradiente en las dos
  máquinas, y v1 (escrita sin datos) no.
- **En SUT-STEL, la máquina limpia, la ventaja es pequeña** (6,5 puntos, menos que la variación entre sorteos: un sorteo
  da 35 %, otro 65 %). No es un resultado como el de HAUST-LDV.
- **En MCC5 la ventaja es grande** (22 puntos, con poca variación), pero la máquina no es limpia respecto a la fecha de corte.
- **El precio son las falsas alarmas.** El bucle encuentra bien las averías de pista (IR y OR), pero marca como avería
  entre la mitad y dos tercios de las ventanas sanas. En MCC5, el gradiente casi no da falsas alarmas porque casi nunca
  da alarma: se le escapan casi todas las averías de pista exterior y de bola. Ninguno de los dos sería desplegable tal cual.
- Las averías de bola siguen siendo el punto débil de las redes escritas (5 % en SUT-STEL), como en las demás máquinas.

Reproducir: `T2W_TARGETS=T5_sutstel python eval_08.py` y `T2W_TARGETS=T6_mcc5_motor python eval_08.py`
(unos 10 min cada uno en 4 CPU; `T2W_QUICK=1` para la prueba rápida).
