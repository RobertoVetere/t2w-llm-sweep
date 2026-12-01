# Experimento 05: lo que escribe el LLM se transfiere a otras máquinas; lo que aprende el gradiente, no

**Pregunta.** Lo aprendido con los 20 casos de CWRU (exp. 04), ¿sirve en una máquina distinta **sin ningún caso etiquetado de ella**?
Al cambiar de máquina solo se cambia la física: la geometría del rodamiento y la velocidad del eje. Algunos métodos reciben además
la línea base de vibración de la máquina sana, como la tendría cualquier programa de mantenimiento.

Protocolo: [`PROTOCOL_HAUST.md`](PROTOCOL_HAUST.md), subido a GitHub antes de descargar los datos (commit `f70c6b9`),
con una desviación de formato documentada antes de ejecutar (`9f544fa`). Resultados: `results_haust.json` (`b5cf28a`).

## Prueba limpia: HAUST-LDV (publicado el 5 de agosto de 2026, después de la fecha de corte del LLM)
Otro laboratorio (Henan University of Science and Technology), otro rodamiento (SKF 6206), otro sensor (vibrómetro láser,
mide velocidad), 1804 rpm, 2 cargas, defectos de picado de 3 tamaños. 1326 ventanas de prueba (102 sanas, 408 por avería). Azar: 25 %.

| Método (ninguna etiqueta de HAUST) | Exactitud equilibrada | Sanas / IR / Bola / OR | Falsas alarmas |
|---|---|---|---|
| **LLM, red escrita sin datos (v1)** | **93,9 %** | 81 / 100 / 94 / 100 | 19/102 |
| **LLM, iteración 3 + línea base sana** | **91,3 %** | 100 / 100 / 65 / 100 | **0/102** |
| LLM, iteración 3 sin línea base | 57,1 % | 1 / 100 / 27 / 100 | 101/102 |
| Gradiente: red escrita + ajuste (5 semillas) | 78,9 ± 0,2 % | 17 / 100 / 99 / 100 | ~85/102 |
| Gradiente: corrección lineal (5 semillas) | 42,3 ± 3,0 % | 54 / 0 / 38 / 78 | ~47/102 |
| Gradiente: CNN (5 semillas) | 23,6 ± 3,3 % | 0 / 33 / 0 / 61 | 102/102 |
| Gradiente: CNN con línea base sana | 37,9 ± 7,3 % | 56 / 40 / 21 / 35 | ~44/102 |

Hipótesis preregistradas: H1 (la iteración 3 + línea base supera al mejor método por gradiente) **sí**; H2 (supera al azar por más de 10 puntos) **sí**.

## Piloto exploratorio: VIT SpectraQuest (Zenodo, 1 de junio de 2026)
Rodamiento MB ER-10K, acelerómetro, 1000/1500/2000 rpm, sin carga, 696 ventanas. Se miró antes de congelar el protocolo,
así que no es una prueba limpia, y en él la línea base sana se calculó con las mismas ventanas sanas que luego se evaluaron.

| Método | Exactitud equilibrada | Falsas alarmas |
|---|---|---|
| LLM v1 | 37,9 % | 15/203 |
| LLM iteración 3 + línea base (señal reescalada, como en el protocolo) | **64,0 %** | **0/203** |
| Gradiente: red escrita + ajuste | 33,7 ± 2,1 % | ~189/203 |
| Gradiente: corrección lineal | 23,0 ± 0,8 % | ~189/203 |
| Gradiente: CNN (sin / con línea base) | 23,7 ± 4,4 % / 14,7 ± 10,6 % | ~189 / ~164 de 203 |

## Qué muestra
1. **En las dos máquinas, lo que escribió el LLM supera a todo lo que aprendió el gradiente con los mismos 20 casos**, y el gradiente
   llena de falsas alarmas la máquina nueva.
2. **El gradiente estropea lo que se transfiere.** El ajuste por gradiente parte de la red v1. En HAUST, v1 sola saca 93,9 %; tras ajustarla
   con los 20 casos de CWRU, 78,9 % y 85 falsas alarmas de 102. Lo que aprendió de los datos de una máquina no vale en la otra.
3. **Lo que se transfiere es la física, no los 20 casos.** En HAUST la mejor red es v1, escrita sin datos; la edición con los 20 casos eliminó
   las falsas alarmas pero perdió bolas con defectos grandes (0,8 y 1,0 mm: 43 % y 52 %). En VIT, en cambio, la edición pasó de 37,9 % a 64,0 %.
4. **El nivel absoluto de vibración no se transfiere**: sin línea base, la iteración 3 cae al 57 %. Con la vibración de la máquina sana como
   referencia, funciona.

## Límites
- Una sola prueba limpia, en un banco de laboratorio a una sola velocidad. Siguiente candidato: MCC5-THU (Tsinghua, SKF 6205, v2 de septiembre de 2026;
  hay una versión anterior de diciembre de 2025, así que no sería limpia del todo).
- Geometría nominal de catálogo del SKF 6206 (el conjunto no la da).
- El piloto se miró antes del protocolo; solo HAUST es limpio.
