# 07 · Sensibilidad en WUST (geometría y ventanas largas)

Exploratorio: WUST ya se evaluó en el [exp. 06](../06_automated_loop). Se repite con la geometría alternativa del rodamiento
(FAG NJ205ECP) y con ventanas largas para las velocidades bajas, sin tocar ninguna red.

- [PROTOCOL.md](PROTOCOL.md): preguntas y variantes fijadas antes de ejecutar, más dos desviaciones registradas tras la prueba rápida.
- [eval_07.py](eval_07.py): evaluación (reutiliza la maquinaria de `eval_06.py`).
- [RESULTADOS.md](RESULTADOS.md) · [results.json](results.json) · [eval_07.log](eval_07.log)

**Resultado:** ni la geometría (−1,3 puntos) ni las ventanas largas (+3,3) explican el fallo en WUST; el LLM sigue por encima del
gradiente en todas las variantes. Fallo más claro: la pista interior casi nunca se reconoce.
