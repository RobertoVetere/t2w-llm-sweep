# Exp. 14, parte A: la red de fisiología, sin datos, en pacientes y aparatos nuevos (3 dic 2026)

`eval14A.py` -> `resultsA.json`. `icu_v1.py` tal cual, escrita por Opus 5.5 sin ver ningún dato. Rival: CNN entrenada
con las 749 alarmas de la reserva (5 semillas). IC del 95 % por remuestreo (10 000 veces).

## T1: prueba oficial de VTaC (482 alarmas de otros pacientes: 137 TV verdaderas, 345 falsas)
| | Exactitud equilibrada | TV verdaderas confirmadas | Falsas alarmas suprimidas | AUC |
|---|---|---|---|---|
| **v1, sin datos** | **0,77** [0,72; 0,81] | 72 % [64; 79] | 82 % [78; 86] | 0,87 |
| CNN con 749 alarmas de VTaC | 0,80 | | | |

Diferencia v1 - CNN: -0,03, IC [-0,09; +0,02]. **Sin diferencia significativa:** la red escrita sin datos rinde como una
red entrenada con 749 alarmas expertas del mismo conjunto.

## T2: Holter limpio (publicado el 17 nov 2026; 6114 segmentos sin TV)
Proporción de segmentos donde se confirmaría una TV (falsa alarma):

| Segmentos | n | v1, sin datos | CNN con VTaC |
|---|---|---|---|
| Todos | 6114 | **7,0 %** | 7,9 % |
| Limpios + N1 | 4861 | **6,0 %** [5,3; 6,6] | 9,0 % |
| Con extrasístoles ventriculares | 876 | **9,8 %** | 31,0 % |
| Con dobletes ventriculares | 83 | **19,3 %** | 66,3 % |
| Con fibrilación auricular | 378 | **12,2 %** | 18,2 % |
| Ruido severo (N2) | 1253 | 10,9 % | 3,5 % |
| Taquicardia supraventricular | 42 | 40,5 % | 15,2 % |

Diferencia v1 - CNN: todos -0,9 puntos, IC [-1,7; -0,1]; limpios + N1 -3,0 puntos, IC [-3,9; -2,2].

## Hipótesis
- **HA1 (T1, exactitud equilibrada ≥ 0,65): se cumple** (límite inferior 0,72).
- **HA2 (T1, sensibilidad ≥ 85 %): no se cumple** (72 %). Deja pasar 28 de cada 100 TV verdaderas. Es el punto débil, y
  para uso clínico, inaceptable.
- **HA3 (T2, limpios y N1 ≤ 10 %): se cumple** (6,0 %).
- **HA4 (T2, menos confirmaciones que la CNN): se cumple** (IC por debajo de 0).

## Lectura
- Una red escrita solo desde la fisiología rinde, sin un solo dato, como una CNN entrenada con 749 alarmas etiquetadas
  por expertos. En otro aparato y otro entorno (Holter ambulatorio) da menos falsas alarmas.
- **Lo más llamativo:** ante extrasístoles y dobletes ventriculares, la causa clásica de falsas alarmas de TV, la CNN
  confirmaría una TV en el 31 % y el 66 % de los segmentos; la red de fisiología, en el 10 % y el 19 %. Sabe que la TV son
  cinco latidos seguidos, no dos.
- Pierde frente a la CNN con ruido severo y con taquicardias supraventriculares.
- **Sensibilidad del 72 %:** no sirve como sustituto de un monitor. Las dos pruebas del arreglo con un solo error
  (`PRUEBA_RAPIDA.md`) no lograron subirla.
- La referencia publicada con miles de casos (AUROC 0,95, otra partición) queda por encima del AUC 0,87 de v1.
