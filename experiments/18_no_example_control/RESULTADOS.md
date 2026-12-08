# Experimento 18: el control sin ejemplo en la bola — resultados (8 dic 2026)

10 agentes de Claude Opus 5.5 (5 en C1, 5 en C0), una iteración cada uno, lanzados **de uno en uno**; los 10 pasaron el
control de reglas. Datos: `results.json`; sandboxes y razonamientos en `runs/`. Medida principal D_B = media del acierto
en Normal y en bola.

## CWRU (prueba limpia)
| | Normal | Pista int. | Bola | Pista ext. | D_B | Exactitud 4 clases |
|---|---|---|---|---|---|---|
| v1 desplegada | 100 | 51 | 2 | 85 | 51,0 | 59,4 |
| **C1, con ejemplo** (media de 5) | 93 | 54 | **47** (9-99) | 84 | **69,9** | 69,4 |
| **C0, sin ejemplo** (media de 5) | 100 | 38 | **19** (2-32) | 80 | **59,3** | 59,1 |
| Prototipo (con el ejemplo) | | | | | 96,1 | 64,6 |
| CNN (con el ejemplo) | | | | | 95,2 | 47,6 |
| Gradiente anclado (con el ejemplo) | | | | | 66,8 | 44,3 |

## Máquinas nuevas con averías de bola (HAUST-LDV, WUST, SUT-STEL, MCC5-THU; alarma calibrada)
D_B medio: C1 63,7 · C0 63,9 · v1 56,2 · prototipo 60,5 · CNN 66,0 · gradiente 61,8. (HS Aalen no tiene bola.)

## Hipótesis
| | Resultado | |
|---|---|---|
| F1 (C1) bola +10 en CWRU | 2 % → 47 % | Sí |
| F2 C1 − C0 en D_B, CWRU | +10,6 [−0,6; 21,2] | El IC incluye 0: según la regla fijada, **no se puede afirmar que el ejemplo aporte**; la estimación apunta a que sí, con 5 sorteos por grupo |
| F3 pista int./ext. no bajan más de 5 (C1) | 54 / 84 frente a 51 / 85 | Sí |
| F3 (C0) | 38 / 80 frente a 51 / 85 | **No**: un agente de C0 anuló la pista interior (0 %) |

Descriptivo: en máquinas nuevas, C1 − C0 = −0,2 [−1,1; 0,9].

## Cómo leerlo, junto con el exp. 16
1. **Pista interior (física de libro):** el ejemplo no aporta (exp. 16: +1,6 en CWRU).
2. **Bola (física pobre):** el ejemplo parece ayudar en la máquina de la que viene (+10,6 en CWRU, no significativo con
   5 sorteos) y **nada en las otras máquinas** (−0,2). Lo que se aprende del ejemplo es local; lo que viaja entre
   máquinas es lo que el LLM ya sabía.
3. **En bola, los métodos con datos ganan al LLM en la propia máquina** (prototipo 96, CNN 95, frente a 70). Es la
   frontera del método: cuando la física no está escrita, el razonamiento no sustituye a los datos.
4. Sin ejemplo hay más riesgo de daños colaterales (un agente de C0 rompió la pista interior; ninguno de C1).
5. Potencia baja (5 por grupo): son indicios, no una ley.
