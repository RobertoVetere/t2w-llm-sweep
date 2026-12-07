# Escrito, no entrenado

**Un LLM arregla un detector de averías ya desplegado a partir de un solo error, y el arreglo sirve en máquinas nuevas.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713965.svg)](https://doi.org/10.5281/zenodo.24713965)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)

[English](README.md) · **Español** · Artículo: [PDF (EN)](paper/t2w_en.pdf) · [PDF (ES)](paper/t2w_es.pdf)

---

Cuando un modelo desplegado falla por primera vez ante un tipo de avería nuevo, lo normal es tener **un** ejemplo, no un dataset. Reentrenar con un ejemplo aporta poco, y el ajuste fino suele desgastar lo que el modelo ya sabía. Este repositorio prueba otra forma de arreglarlo: un modelo de lenguaje lee el código de la red y el error, **razona con la física y escribe el arreglo directamente en los pesos**. Sin gradientes, sin optimizador y sin búsquedas automáticas que maximicen el acierto.

## El resultado en un párrafo

En un detector de averías de rodamientos por vibración al que se le ha quitado una clase, con **una ventana de la avería que no detectó y cinco ventanas sanas**, el LLM recupera la detección de pista interior y exterior en **+77 a +86 puntos** sin romper las demás clases. Lo consiguen **tres LLM de dos fabricantes** (Claude Opus 5.5, Claude Sonnet 5.5 y el modelo abierto Qwen3.8-27B en una sola GPU), y ganan a todos los rivales con la misma información (un gradiente anclado, incluso con la configuración elegida mirando la prueba; una regla de curtosis de libro; un parche de prototipo; una CNN) en una prueba limpia de CWRU **y de media en cinco máquinas de otros laboratorios, cuatro de ellas publicadas después de la fecha de corte del LLM**, con intervalos de confianza del 95 % por encima de cero. Las averías de bola, sin una firma espectral limpia, son el caso difícil.

![Resultado principal](docs/img/resultado_principal.png)

| Avería no detectada | Red | CWRU, prueba limpia | Media de 5 máquinas nuevas |
|---|---|---|---|
| Pista interior | Red desplegada (sin ese detector) | 46,7 | 45,6 |
| | Claude Opus 5.5 · Sonnet 5.5 · **Qwen3.8-27B** | 65,9 · 66,0 · **66,1** | 66,8 · 65,5 · **66,2** |
| | Mejor rival | 57,2 (prototipo) | 48,9 (gradiente, elegido mirando la prueba) |
| Pista exterior | Red desplegada (sin ese detector) | 38,1 | 42,9 |
| | Claude Opus 5.5 · Sonnet 5.5 · **Qwen3.8-27B** | 59,5 · 59,5 · **57,9** | 59,3 · 59,6 · **59,1** |
| | Mejor rival | 55,3 (gradiente, elegido mirando la prueba) | 43,0 (prototipo) |

*Exactitud equilibrada (%), media de 5 sorteos del error único. Máquinas nuevas: HAUST-LDV, HS Aalen 6314, WUST, SUT-STEL y MCC5-THU, con el umbral de alarma calibrado con la grabación sana de cada máquina. Fuentes: [exp. 11](experiments/11_generality/RESULTADOS.md), [exp. 12](experiments/12_other_vendor/RESULTADOS.md).*

## Todo lo que hemos probado

Quince experimentos, en el orden en que se hicieron. Cada uno tiene un protocolo guardado en git **antes** de su evaluación.

| # | Pregunta | Respuesta | Estado |
|---|---|---|---|
| [01](experiments/01_cwru_zero_data) | ¿Puede un LLM escribir una red de averías de rodamientos desde la física, sin ningún dato? | Sí: 58,5 % en 4 clases (azar: 25 %). Como punto de partida equivale a 1–3 ejemplos etiquetados por clase. | Hecho |
| [02](experiments/02_task_battery) | ¿Funciona fuera de los rodamientos? | Dígitos 60 %, actividad humana 60,5 %, voz 47 %: entre 2,3 y 6 veces el azar. | Hecho |
| [03](experiments/03_llm_size_sweep) | ¿Pueden hacerlo LLM abiertos pequeños? | No: Qwen2.5 de 0,5B a 14B, 0 redes que funcionen de 15. | Hecho |
| [04](experiments/04_online_weight_learning) | ¿Puede el LLM instalar una clase ausente con 20 casos? | Bola del 0 al 79–83 %, global 85,5 % en prueba limpia, empatado con el ajuste por gradiente. | Hecho |
| [05](experiments/05_cross_machine) | ¿Se lleva la red editada a una máquina publicada después del corte? | HAUST-LDV: 91,3–93,9 % las redes del LLM frente a 23,6–78,9 % los métodos por gradiente. | Hecho |
| [06](experiments/06_automated_loop) | ¿Se sostiene con un bucle automático, 5 sorteos y 4 máquinas? | En parte: en la misma máquina gana el gradiente (83,1 frente a 74,1 %); el LLM gana con claridad en 1 de 3 máquinas nuevas. | Hecho |
| [07](experiments/07_sensitivity) | ¿Por qué falla todo en WUST? | No es la geometría ni la longitud de ventana: es física que ninguna red modela. | Exploratorio |
| [08](experiments/08_new_machines) | ¿Y en dos máquinas más (SUT-STEL, MCC5-THU)? | El LLM va delante, por poco en SUT-STEL (53,4 frente a 46,9 %) y por mucho en MCC5 (67,0 frente a 45,3 %), con muchas falsas alarmas. | Hecho |
| [09](experiments/09_alarm_calibration) | ¿Y si se calibra la alarma de todos los métodos con datos sanos? | Las falsas alarmas bajan del 48 % al 7,6 %, pero también desaparece casi toda la ventaja del LLM en máquinas nuevas. | Exploratorio |
| [10](experiments/10_one_case) | ¿Puede el LLM arreglar el detector con **un** error? | Bola del 2 al 42 % en CWRU sin romper nada; 57,7 % en máquinas nuevas frente a 35,7 % (gradiente) y 48,0 % (prototipo). | Hecho |
| [11](experiments/11_generality) | ¿Se generaliza el error único (otras averías, segundo LLM, rivales más fuertes, IC)? | Sí en pista interior y exterior con los dos LLM: 19 de 24 contrastes en CWRU y 24 de 24 en máquinas nuevas a favor del LLM. La bola es el caso débil. | Hecho |
| [12](experiments/12_other_vendor) | ¿Y con un modelo abierto de otro fabricante? | Qwen3.8-27B cumple las cuatro hipótesis en averías de pista, con casi los mismos números que Opus y Sonnet. | Etapa 1 (pistas) |
| [13](experiments/13_second_domain) | Segundo dominio: barras rotas del rotor desde la corriente del motor | Red de física sin datos: 1,00 en LIMAN-C con el umbral fijado con grabaciones sanas. Un error en el motor WEG: 0,80 (Opus) y 0,77 (Sonnet), por encima de todos los rivales, pero el arreglo rompe la detección de excentricidad en MCC5. | Hecho (aún no está en el artículo) |
| [14](experiments/14_icu_alarms) | Tercer dominio: alarmas de taquicardia ventricular en la UCI | Red de fisiología sin datos: 0,77 de exactitud equilibrada frente a 0,80 de una CNN entrenada con 749 alarmas (sin diferencia significativa); solo 72 % de sensibilidad. | Parte A hecha; la parte B no pasó su prueba rápida |
| [15](experiments/15_rail_axlebox) | Rodamientos de caja de grasa ferroviaria, un error del taller | En el banco ferroviario un error arregla todas las averías de pista (0,99–1,00); no se lleva a WUST ni a Aalen. | **Provisional** |

![Transferencia a otra máquina](docs/img/transferencia.png)

## Cómo garantizamos que no hay trampa

- **Preregistro por commits.** Cada protocolo, red y edición de pesos se guardó en este repositorio público *antes* de evaluarse. `git log` conserva las fechas reales y las redes congeladas tienen su SHA-256.
- **Una sola evaluación.** Si algo se cambia después de ver un resultado, se publica como versión nueva junto a la anterior, nunca en su lugar (ver el experimento 02, ajuste v1 frente a v2).
- **Pruebas limpias.** Grabaciones que nadie miró hasta la evaluación final y máquinas publicadas después de la fecha de corte del LLM (junio de 2026): HAUST-LDV, HS Aalen, WUST y SUT-STEL.
- **La misma información para todos.** Cada rival recibe exactamente los mismos casos que el LLM; los métodos por gradiente corren con 5 semillas, y a uno se le deja incluso elegir su configuración mirando la prueba.
- **No se entrena nada.** Ni gradientes, ni optimizadores, ni mínimos cuadrados, ni búsquedas automáticas del acierto, ni copiar ejemplos a los pesos. Cada peso sale de una fórmula o de un razonamiento escrito en el código; cada edición explica en su cabecera qué vio, qué cambia y por qué.
- **Transcripciones completas.** Las ejecuciones de los agentes (`experiments/*/runs/`) guardan cada sandbox y su transcripción.

## Reproducir

Todas las evaluaciones corren en CPU. Python 3.13.

```bash
git clone https://github.com/RobertoVetere/t2w-llm-sweep && cd t2w-llm-sweep
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
bash scripts/get_data.sh                       # todos los datasets públicos en ./data (unos 25 GB)
T2W_ONLY="cwru haust" bash scripts/get_data.sh  # o solo algunos bloques
```

Cada carpeta de experimento tiene su protocolo, las redes y ediciones, un script de evaluación y su archivo de resultados. El trabajo de los agentes ya está en el repositorio, así que reproducir es volver a lanzar la evaluación:

| Experimento | Orden (dentro de su carpeta) | Salida |
|---|---|---|
| 01 | `python evaluate.py && python ft_experiment.py` | `results_*.json` |
| 02 | `for t in digits har fsdd; do python run_tasks.py $t; python run_residual.py $t; done` | `results_*.json` |
| 03 | *Actions → llm-sweep → Run workflow* (GitHub Actions) | `RESULTADOS.md` |
| 04 | `python report.py v1 && python final_eval.py && python final_eval_B.py` | `results_final*.json` |
| 05 | `python pilot_vit.py && python eval_haust.py` | `results_*.json` |
| 06–09 | `python eval_06.py` (y `eval_07.py`, `eval_08.py`, `eval_09.py`) | `results*.json` |
| 10 | `python eval_10.py` | `results*.json` |
| 11 | `python eval_11.py && python analyze_11.py` | `analysis.json` |
| 12 | `python eval_12.py && python analyze_12.py` | `analysis.json` |
| 13 | `python eval13A.py && python eval13C.py` | `resultsA.json`, `resultsC.json` |
| 14 | `python eval14A.py` | `resultsA.json` |
| 15 | `python eval15.py --provisional` | `results15_provisional.json` |

**Datos.** CWRU Bearing Data Center, UCI HAR, Free Spoken Digit Dataset, VIT SpectraQuest, HAUST-LDV, HS Aalen 6314, rodamientos de rodillos cilíndricos de WUST, SUT-STEL, MCC5-THU Motor, LIMAN-C, barra de rotor taladrada de WEG, VTaC (PhysioNet), Noise Holter Database (PhysioNet) y la base de rodamientos ferroviarios del CITEF-UPM. Todos son públicos y mantienen su propia licencia; `scripts/get_data.sh` deja constancia de dónde sale cada archivo. Mendeley Data a veces responde a las descargas automáticas con una comprobación anti-bots: en ese caso el script apunta los archivos afectados en `data/FAILED.txt` para bajarlos desde el navegador.

## Estructura del repositorio

```
experiments/NN_nombre/    una carpeta por experimento
  PROTOCOL*.md            preregistro (guardado antes de la evaluación)
  *.py                    redes, carga de datos, arnés, evaluación
  edits/ o runs/          las ediciones de pesos del LLM, o el sandbox y la transcripción de cada agente
  RESULTADOS*.md, *.json  resultados
paper/                    artículo en LaTeX y PDF, inglés y castellano
docs/                     trabajo relacionado, resultados adicionales, figuras
scripts/get_data.sh       descarga de todos los datos
requirements.txt          versiones exactas de los paquetes
```

## Fechas y procedencia

Cada resultado se puede fechar con registros públicos.

| Fecha (UTC) | Registro | Qué deja fijado |
|---|---|---|
| 5 nov 2026 | Repositorio público en GitHub (primer commit `c9e8b6a`) | Inicio del proyecto |
| 1 dic 2026 | Zenodo [10.5281/zenodo.24713966](https://doi.org/10.5281/zenodo.24713966) | Experimentos 01–04 |
| 2 dic 2026, 21:46 | Zenodo [10.5281/zenodo.24762478](https://doi.org/10.5281/zenodo.24762478) | Experimentos 05–11 y el resultado del error único |
| 7 dic 2026 | Zenodo [10.5281/zenodo.24950205](https://doi.org/10.5281/zenodo.24950205) | Experimento 12 (Qwen3.8-27B) y el artículo revisado |

El DOI de concepto [10.5281/zenodo.24713965](https://doi.org/10.5281/zenodo.24713965) apunta siempre a la última versión.

## Trabajo relacionado

Lo más cercano es **Weight-Space Programming** (MIT CSAIL, 2 nov 2026): un modelo de frontera lee y edita los pesos de un modelo de lenguaje sin gradientes, sobre todo para *quitar* comportamientos no deseados. Este proyecto se centra en otro escenario, práctico: la **monitorización de máquinas**, donde un detector desplegado se encuentra con una avería nueva y el arreglo tiene que **añadir** una capacidad que falta a partir de un error, sin romper lo que funciona, y servir en otras máquinas, comparado de tú a tú con métodos por gradiente que reciben el mismo ejemplo. Más en el artículo y en [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

## Límites (leer antes de citar)

- **La bola es el caso débil.** En CWRU, Opus no se separa del parche de prototipo y uno de los cinco agentes de Sonnet rompió la red.
- **Con 20 casos la ventaja se diluye.** Una sesión guiada a mano empata con el ajuste por gradiente; el bucle automático queda por detrás en la misma máquina.
- **La calibración de la alarma importa.** Con el umbral de todos los métodos fijado con la grabación sana, buena parte de la ventaja del LLM en máquinas nuevas desaparece; en parte era un problema de umbral de los métodos por gradiente.
- **Hay máquinas donde no funciona nadie.** En WUST y en HS Aalen ninguna red, escrita o entrenada, funciona bien.
- **Un arreglo puede tener efectos en otro sitio.** En el experimento 13, el arreglo del motor rompe la detección de excentricidad en otro motor.
- **Contaminación.** CWRU, HAR, FSDD y MCC5-THU son anteriores al entrenamiento de los LLM; cuatro de las cinco máquinas de rodamientos nuevas se publicaron después del corte de Claude. La fecha de corte de Qwen no es pública, así que la garantía de "máquina no vista" solo vale para Claude.
- **Los experimentos 13–15 aún no están en el artículo, y el 15 es provisional** (faltan 15 agentes de la segunda iteración).
- A los agentes se les pide, pero no se les impone, que no salgan de su sandbox.

## Citar

```bibtex
@software{vetere2026written,
  author    = {Vetere, Roberto},
  title     = {Written, Not Trained: An {LLM} Repairs a Deployed Fault Detector from a Single Error,
               and the Repair Carries Over to New Machines},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24713965},
  url       = {https://github.com/RobertoVetere/t2w-llm-sweep}
}
```

Ver también [`CITATION.cff`](CITATION.cff).

## Uso de IA

Es una investigación sobre lo que pueden hacer los LLM, hecha con LLM. Las redes, las ediciones de pesos y los análisis los escribieron Claude Opus 5.5 y Claude Sonnet 5.5 (Anthropic) y Qwen3.8-27B (Alibaba, pesos abiertos), en sesiones de investigación diseñadas, dirigidas y revisadas por el autor. Todos los prompts y transcripciones están en el repositorio.

## Licencia

Código y resultados: [MIT](LICENSE) © 2026 Roberto Vetere. Los datasets no se redistribuyen aquí y mantienen su propia licencia.
