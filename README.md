# Text-to-Weights (t2w)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713965.svg)](https://doi.org/10.5281/zenodo.24713965)

### Con un solo error, un LLM arregla razonando una red desplegada sin romperla, y el arreglo funciona en máquinas nuevas; el gradiente con lo mismo aprende poco o desgasta lo que la red ya sabía

> **English summary.** When a deployed model first misses a new kind of fault, there is usually a single example of it. We test whether a frontier LLM can repair the model from that example by *writing the fix directly into its weights*, with no gradients, optimizers or automated search. **(1) One error.** On a vibration-based bearing-fault detector with one fault class deleted, given one window of the missed fault and five healthy windows, the LLM restores inner- and outer-race detection (**+77 to +86 points**) without touching the other classes, with three LLMs from two vendors (Claude Opus 5.5, Claude Sonnet 5.5 and the open Qwen3.8-27B on one GPU), and beats every rival (an anchored gradient even with its configuration chosen on the test, a textbook kurtosis rule, a one-shot prototype patch and a CNN) on a clean CWRU test and on average over **five machines from other laboratories, four published after the LLM's training cutoff**, with 95 % confidence intervals above zero. Ball faults, which lack a clean spectral signature, are the hard case. **(2) Twenty cases.** With 20 labelled cases the two approaches end up close: a hand-run session ties gradient fine-tuning (**85.5 %** each), an automated loop falls behind (**74.1 vs 83.1 %**), and much of the LLM's lead on new machines disappears once every method's alarm threshold is set from a healthy recording. Every protocol was committed to this public repository before its evaluation. Paper: [`paper/t2w_en.pdf`](paper/t2w_en.pdf) ([castellano](paper/t2w_es.pdf)).

![Resultado principal](docs/img/resultado_principal.png)

![Transferencia a otra máquina](docs/img/transferencia.png)

![Bucle automático con 5 sorteos y 4 máquinas](docs/img/bucle_automatico.png)

---

## La pregunta

Entrenar una red exige un dataset. En la industria ese dataset casi nunca existe: los fallos son raros, caros de provocar y cambian con cada máquina. **¿Puede un LLM ocupar el lugar del entrenamiento?** Es decir: escribir los pesos de una red a partir de conocimiento y, cuando llegan unos pocos casos nuevos, corregirlos razonando, sin descenso de gradiente.

Lo único prohibido en todo el proyecto es **entrenar**: gradientes, optimizadores, ajustes por mínimos cuadrados, búsquedas automáticas que maximicen el acierto y copiar ejemplos a los pesos. Todo valor de cada peso sale de una fórmula o de un razonamiento escrito en el código.

## Resultados clave

| | Resultado |
|---|---|
| **Redes escritas sin ningún dato** (exp. 01–02) | En 4 tareas reales y 3 modalidades (vibración, imagen, sensores del móvil, voz) aciertan entre 2,3 y 6 veces más que el azar: 58,5 % rodamientos, 60 % dígitos, 60,5 % actividad y 47 % voz. |
| **Lo que vale la descripción de un LLM** (exp. 01–02) | Como punto de partida equivale a 1–3 ejemplos etiquetados por clase. En rodamientos probados a otras velocidades, +8–10 puntos incluso con todos los datos. |
| **Escala** (exp. 03) | Qwen2.5 de 0,5B a 14B no consigue escribir ni una red que funcione (0 de 15 intentos). La capacidad no es trivial. |
| **Bucle automático, 5 sorteos, 4 máquinas** (exp. 06) | Cada iteración la hace un agente nuevo con prompt fijo y reglas comprobadas por código. En la misma máquina, el ajuste por gradiente gana al bucle (83,1 % frente a 74,1 %). En HAUST-LDV se confirma la ventaja (91,8 % frente a 77,5 %). En HS Aalen y WUST (oct. y nov. de 2026) todos los métodos fallan (≤ 53 % y ≤ 38 %). Lo escrito por el LLM nunca queda por debajo del gradiente en una máquina nueva, pero solo le saca ventaja clara en una de tres. |
| **¿Por qué falla WUST?** (exp. 07, exploratorio) | Repetido con la otra geometría de catálogo del rodamiento y con ventanas de hasta 2,5 s: la geometría no cambia nada (−1,3 puntos) y las ventanas largas suben solo 3,3 puntos (36,5 → 39,8 %). La pista interior casi nunca se reconoce. El fallo no es de configuración: es física que ninguna red, escrita o entrenada, modela. |
| **Dos máquinas más** (exp. 08, redes congeladas) | En SUT-STEL (publicada el 29 nov 2026) lo escrito por el LLM vuelve a ganar al gradiente, pero por poco: 53,4 frente a 46,9 %, menos que la variación entre sorteos. En MCC5-THU Motor (anterior a la fecha de corte) gana por mucho: 67,0 frente a 45,3 %. En las dos, el precio son muchas falsas alarmas (67 % y 48 % de las ventanas sanas). |
| **Calibrar la alarma** (exp. 09, exploratorio) | Fijar el umbral con la grabación sana de cada máquina (percentil 95, igual para todos) baja las falsas alarmas del LLM del 48 % al 7,6 % sin perder exactitud. Pero también arregla al gradiente: en HAUST-LDV la ventaja del LLM pasa de 14 a 2,7 puntos. Con la regla, el LLM tiene la mejor media en las cinco máquinas nuevas, pero solo con ventaja clara en MCC5-THU (no limpia). |
| **Un solo caso** (exp. 10) | Con una sola ventana de bola mal clasificada (más 5 sanas), el LLM sube la detección de bolas en CWRU del 2 al 42 % sin tocar las demás clases. El gradiente con ese mismo caso olvida lo que v1 sabía (34,7 % frente a 68,9 %). En las cinco máquinas nuevas el arreglo del LLM gana a todos: 57,7 % de media, frente a 35,7 % del gradiente y 48,0 % de un parche clásico de prototipo; en HAUST-LDV, del 78,4 % al 95,8 %. |
| **Otras averías y otro LLM** (exp. 11) | Lo mismo con pista interior y pista exterior (quitando su detector de v1) y con Claude Sonnet 5.5 además de Opus 5.5, frente a un gradiente anclado que parte de v1, una regla de curtosis de libro, el prototipo y una CNN, con IC 95 %. En pista interior y exterior, con los dos LLM, el LLM gana a todos en CWRU y en las cinco máquinas nuevas (p. ej. IR: 66 % frente a 45–49 %), también al gradiente con la mejor configuración elegida mirando la prueba. En bola gana a todos en las máquinas nuevas, pero en CWRU Opus no se separa del prototipo y un agente de Sonnet de cinco rompió la red. |
| **Otro fabricante** (exp. 12, primera etapa) | Lo mismo con Qwen3.8-27B, un modelo abierto de Alibaba en una sola GPU, en las averías de pista: mismos casos, mismo prompt y mismos rivales. Se cumplen las cuatro hipótesis frente a todos los rivales, con IC 95 % por encima de 0: 66,1 % (IR) y 57,9 % (OR) en CWRU, 66,2 % y 59,1 % de media en las cinco máquinas nuevas, casi lo mismo que Opus y Sonnet. La bola queda para la segunda etapa. |
| **Transferencia a otra máquina sin casos nuevos** (exp. 05) | En HAUST-LDV (publicado en agosto de 2026, después de la fecha de corte del LLM), las redes escritas por el LLM sacan **91,3–93,9 %**; los métodos por gradiente entrenados con los mismos 20 casos, **23,6–78,9 %**, con falsas alarmas en la mayoría de las ventanas sanas. El ajuste por gradiente estropea la transferencia de la red de la que parte (93,9 → 78,9 %). |
| **Aprendizaje sobre la marcha sin entrenar** (exp. 04) | Con 20 casos y 3 iteraciones de edición, la detección de bola pasa del 0 % al 79–83 % y el acierto global del 59 % al **85,5 %** en una prueba limpia, igual que el gradiente con los mismos datos. Cero falsas alarmas. |

## Experimentos

| # | Carpeta | Qué se prueba | Documentación |
|---|---|---|---|
| 01 | [`experiments/01_cwru_zero_data`](experiments/01_cwru_zero_data) | Red de diagnóstico de rodamientos escrita desde la física, sin datos, más su uso como punto de partida para entrenar con pocos datos. | [Protocolo](experiments/01_cwru_zero_data/PROTOCOL.md) · [Resultados](experiments/01_cwru_zero_data/RESULTADOS_v1.md) |
| 02 | [`experiments/02_task_battery`](experiments/02_task_battery) | La misma idea en dígitos manuscritos, actividad humana (UCI HAR) y voz (FSDD). | [Protocolo](experiments/02_task_battery/PROTOCOL_tasks.md) · [Resultados](docs/RESULTADOS_v2_bateria.md) |
| 03 | [`experiments/03_llm_size_sweep`](experiments/03_llm_size_sweep) | El mismo encargo a Qwen2.5 0,5B–14B oficiales (SHA-256 verificado), ejecutado en GitHub Actions. | [Resultados](experiments/03_llm_size_sweep/RESULTADOS.md) |
| **06** | [`experiments/06_automated_loop`](experiments/06_automated_loop) | **Bucle automático con agentes nuevos y prompt fijo, 5 sorteos de los 20 casos, evaluación en CWRU y en tres máquinas publicadas después de la fecha de corte del LLM.** | [Protocolo](experiments/06_automated_loop/PROTOCOL.md) · [**Resultados**](experiments/06_automated_loop/RESULTADOS.md) |
| **07** | [`experiments/07_sensitivity`](experiments/07_sensitivity) | **Sensibilidad exploratoria en WUST: geometría alternativa del rodamiento y ventanas largas para velocidades bajas.** | [Protocolo](experiments/07_sensitivity/PROTOCOL.md) · [**Resultados**](experiments/07_sensitivity/RESULTADOS.md) |
| **08** | [`experiments/08_new_machines`](experiments/08_new_machines) | **Las redes congeladas en dos máquinas más: SUT-STEL (publicada el 29 nov 2026) y MCC5-THU Motor (anterior a la fecha de corte, aparte).** | [Protocolo](experiments/08_new_machines/PROTOCOL.md) · [**Resultados**](experiments/08_new_machines/RESULTADOS.md) |
| **09** | [`experiments/09_alarm_calibration`](experiments/09_alarm_calibration) | **Exploratorio: umbral de alarma calibrado con la grabación sana, igual para todos los métodos.** | [Protocolo](experiments/09_alarm_calibration/PROTOCOL.md) · [**Resultados**](experiments/09_alarm_calibration/RESULTADOS.md) |
| **10** | [`experiments/10_one_case`](experiments/10_one_case) | **Arreglar el detector con un solo caso: el LLM frente al gradiente, una CNN y un parche de prototipo, con la misma información.** | [Protocolo](experiments/10_one_case/PROTOCOL.md) · [**Resultados**](experiments/10_one_case/RESULTADOS.md) |
| **11** | [`experiments/11_generality`](experiments/11_generality) | **¿Se sostiene el caso único? Pista interior y exterior, un segundo LLM (Sonnet 5.5), gradiente anclado con 18 configuraciones, regla de curtosis e IC 95 %.** | [Protocolo](experiments/11_generality/PROTOCOL.md) · [**Resultados**](experiments/11_generality/RESULTADOS.md) |
| **12** | [`experiments/12_other_vendor`](experiments/12_other_vendor) | **El caso único con un modelo abierto de otro fabricante (Qwen3.8-27B). Primera etapa: averías de pista.** | [Protocolo](experiments/12_other_vendor/PROTOCOL.md) · [**Resultados**](experiments/12_other_vendor/RESULTADOS.md) |
| **05** | [`experiments/05_cross_machine`](experiments/05_cross_machine) | **Lo aprendido con los 20 casos de CWRU, llevado a otras máquinas sin ninguna etiqueta suya: piloto con VIT y prueba limpia preregistrada con HAUST-LDV.** | [Protocolo](experiments/05_cross_machine/PROTOCOL_HAUST.md) · [**Resultados**](experiments/05_cross_machine/RESULTADOS.md) |
| **04** | [`experiments/04_online_weight_learning`](experiments/04_online_weight_learning) | **Un LLM instala una capacidad ausente en una red desplegada editando sus pesos, frente al gradiente con los mismos 20 casos.** | [Protocolos A](experiments/04_online_weight_learning/PROTOCOL.md) y [B](experiments/04_online_weight_learning/PROTOCOL_B.md) · [**Resultados**](experiments/04_online_weight_learning/RESULTADOS.md) |

## Cómo garantizamos que no hay trampa

- **Preregistro por commits.** Cada protocolo, cada red y cada edición se guardó en git *antes* de evaluar. El historial (`git log`) conserva las fechas reales, y los pesos de las redes congeladas tienen su SHA-256 en el repo.
- **Una sola evaluación.** Si algo se cambia después de ver un resultado, se publica como versión nueva junto a la anterior, nunca en su lugar. El experimento 02 tiene un ejemplo explícito (v1 frente a v2 del ajuste).
- **Prueba limpia.** En el experimento 04, al haber mirado una prueba durante la fase A, se añadió una segunda con grabaciones distintas que nadie miró hasta la evaluación final.
- **Mismos datos para todos.** Todos los métodos por gradiente usan exactamente los mismos 20 casos que el LLM, con 5 semillas.
- **Todo el razonamiento del LLM está en el código.** Cada edición (`experiments/04_online_weight_learning/edits/`) explica en su cabecera qué vio, qué cambia y por qué.

## Relación con el trabajo previo

El trabajo más cercano es **Weight-Space Programming** (MIT CSAIL, 2 nov 2026): GPT-6 Astra lee y edita pesos sin gradientes y elimina, por ejemplo, los bucles de razonamiento de Qwen3.5-0.8B. Sus propios autores y la prensa señalan que la edición sirve para **quitar obstáculos, no para instalar capacidades nuevas**. Este proyecto aporta precisamente eso: **instalar una capacidad ausente a partir de pocos casos**, en un bucle iterativo, con datos industriales reales y cambio de condiciones, **comparado contra el gradiente con exactamente los mismos ejemplos**. Más detalle en [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

## Límites (leer antes de citar)

- Casi todo usa un solo LLM (Claude Opus 5.5); el exp. 11 añade Claude Sonnet 5.5 y el exp. 12 Qwen3.8-27B, de otro fabricante (por ahora en averías de pista), y los dos dan casi los mismos números. El experimento 04 usó un solo sorteo; el 06 repite con 5 sorteos y un bucle automático, y queda por debajo del ajuste por gradiente en la misma máquina.
- En el experimento 06 cada iteración la hace un agente nuevo con un prompt fijo, pero se le pide (no se le impone) que no salga de su sandbox, y no se exporta el registro completo de sus herramientas.
- CWRU, dígitos, HAR y FSDD son datasets públicos y muy conocidos. El experimento 05 añade una prueba con HAUST-LDV, publicado después de la fecha de corte del LLM, pero es un solo banco de laboratorio a una sola velocidad; faltan más máquinas.
- **Con un solo caso nuevo (exp. 10), el LLM sí gana con claridad:** arregla el detector sin romperlo y el arreglo viaja a las máquinas nuevas, mientras que el gradiente con ese caso olvida lo que v1 sabía. Es donde razonar con física marca la diferencia frente a aprender de los datos.
- **El exp. 11 lo confirma con pista interior y exterior y con un segundo LLM**, frente a rivales más fuertes y con IC 95 %. El caso más débil es la bola: en CWRU, Opus no se separa del prototipo y uno de los diez agentes de bola (Sonnet) rompió la red.
- Con el umbral de alarma calibrado con la grabación sana (exp. 09), buena parte de la ventaja en HAUST-LDV desaparece: era sobre todo un problema de umbral del gradiente. Lo escrito por el LLM tiene la mejor media en las cinco máquinas nuevas, pero solo con ventaja clara en una, y no limpia.
- En las cinco máquinas nuevas, lo escrito por el LLM nunca queda por debajo del gradiente, pero solo le saca una ventaja clara en dos: HAUST-LDV (limpia) y MCC5-THU Motor (anterior a la fecha de corte). En SUT-STEL la ventaja es menor que la variación entre sorteos, y en las otras dos no funciona nadie. Donde gana, suele ser con muchas falsas alarmas.
- La transferencia funciona en una de tres máquinas nuevas del exp. 06 (HAUST-LDV). En HS Aalen y en WUST ningún método funciona bien. En WUST, el exp. 07 descarta la geometría y las ventanas cortas como causa: es física que ninguna de las redes modela (análisis exploratorio, sobre una máquina ya vista).
- Dos redes del bucle fallan con geometrías nuevas (logits no finitos o no se construyen): cuentan como "sin alarma".
- Las redes escritas a mano funcionan donde el fenómeno se puede describir con física o reglas. Donde nadie sabe explicar el patrón, el entrenamiento sigue siendo necesario.

## Reproducir

```bash
git clone https://github.com/RobertoVetere/t2w-llm-sweep && cd t2w-llm-sweep
pip install torch numpy scipy scikit-learn matplotlib
./scripts/get_data.sh                      # descarga CWRU, UCI HAR y FSDD en ./data

# 01: red de rodamientos sin datos (evaluación ciega) y punto de partida
cd experiments/01_cwru_zero_data && python evaluate.py && python ft_experiment.py && cd -
# 02: batería de tareas
cd experiments/02_task_battery && for t in digits har fsdd; do python run_tasks.py $t; python run_residual.py $t; done && cd -
# 04: aprendizaje sobre la marcha (informes, ediciones y evaluación final de las fases A y B)
cd experiments/04_online_weight_learning && python report.py v1 && python final_eval.py && python final_eval_B.py && cd -
# 05: transferencia a otras máquinas (piloto VIT y prueba limpia HAUST-LDV)
cd experiments/05_cross_machine && python pilot_vit.py && python eval_haust.py && cd -
# 06: bucle automático (los agentes ya están en runs/; esto repite la evaluación)
cd experiments/06_automated_loop && python eval_06.py
```
El experimento 03 se lanza desde *Actions → llm-sweep → Run workflow*.

## Estructura

```
experiments/
  01_cwru_zero_data/        red escrita desde la física, evaluación ciega, punto de partida
  02_task_battery/          dígitos, actividad humana, voz
  03_llm_size_sweep/        Qwen 0,5B–14B escribiendo la misma red (GitHub Actions)
  04_online_weight_learning/
    PROTOCOL*.md            preregistros
    reports/                lo que leyó el LLM en cada iteración
    edits/iter{1,2,3}.py    las ediciones de pesos, con su razonamiento
    results_final*.json     resultados
  05_cross_machine/         transferencia a otras máquinas sin casos nuevos (VIT, HAUST-LDV)
  06_automated_loop/        bucle automático: arnés, prompt fijo, 5 sorteos, 4 máquinas
  07_sensitivity/           sensibilidad en WUST: geometría y ventanas largas
  08_new_machines/          redes congeladas en SUT-STEL y MCC5-THU Motor
  09_alarm_calibration/     umbral de alarma calibrado con la línea base sana
  10_one_case/              arreglar el detector con un solo caso
  11_generality/            otras averías, otro LLM y rivales más fuertes con un solo caso
  12_other_vendor/          el caso único con Qwen3.8-27B, de otro fabricante
docs/                       trabajo relacionado, resultados de la batería, figuras
paper/                      artículo (LaTeX y PDF, inglés y castellano)
scripts/get_data.sh         descarga de datos
```

## Citar

```bibtex
@software{t2w2026,
  title  = {Text-to-Weights (t2w): an LLM installs a missing fault detector in a deployed network from 20 cases, without gradients},
  author = {Vetere, Roberto},
  year   = {2026},
  doi    = {10.5281/zenodo.24713965},
  url    = {https://github.com/RobertoVetere/t2w-llm-sweep}
}
```

Código y resultados públicos en GitHub desde el 5 de noviembre de 2026; archivado en Zenodo el 1 de diciembre de 2026.

---
Proyecto de Roberto Vetere. Redes, ediciones y análisis escritos por Claude Opus 5.5 (Anthropic) en sesiones de investigación guiadas.
