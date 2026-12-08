# Experimento 21: ¿lo pueden leer modelos pequeños y de otros fabricantes?

Congelado antes de pedir ninguna predicción (8 dic 2026). La verdad ya existe (exp. 20, `truth.json`), pero los
predictores de aquí son modelos externos sin acceso a ella; las predicciones las genera un script fijo
(`predict_21.py`), sin intervención humana.

## Pregunta
En el exp. 20, Opus y Sonnet (Anthropic) aciertan qué red fallará leyendo su manual (AUC 0,91 y 0,81 dentro de
máquina × resultado). Objeción: Claude leyendo notas de Claude. Aquí se prueba si **la información está en el manual**:
predictores de otros fabricantes y pequeños.

## Predictores (servidos en Modal con vLLM, temperatura 0, sin razonamiento extendido, una llamada por red)
- **Qwen3.8-27B** (Alibaba, BF16).
- **Gemma 4 E4B** (Google, BF16, ~4B efectivos).
- **Qwen3-4B** (Alibaba, BF16).
Condiciones A (manual propio) y B (manual de otra red, la misma permutación del exp. 20). Mismas 35 redes, máquinas
y resultados del exp. 20. A diferencia del exp. 20, cada red se predice en una llamada aparte (estos modelos no ven
las 35 a la vez); se declara.

## Medida y hipótesis (T2-T6, AUC medio dentro de máquina × resultado, IC 95 % remuestreando redes)
- **S1.** Qwen3.8-27B: A − B > 0.
- **S2.** Gemma 4 E4B: A − B > 0.
- **S3.** Qwen3-4B: A − B > 0.
Las casillas que el modelo no devuelve bien valen 0,5 y se cuentan. Se publica todo.

## Desviación (antes de calcular ninguna puntuación)
En la primera llamada, Qwen3.8-27B devolvió el JSON con nombres de máquina propios ("T3_hs_aalen" en vez de
"T3_aalen_6314"), y el analizador dejó esas casillas en 0,5. Se cambia el analizador para reconocer cada máquina por
su prefijo "T1"…"T6" y se vuelven a leer las respuestas ya guardadas (`predict_21.py reparse`), sin nuevas llamadas.
