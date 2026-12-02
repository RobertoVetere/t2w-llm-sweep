# Estado del exp. 11 (2 dic 2026, 20:00) — para retomar sin repetir nada

Hecho y subido:
- Protocolo, redes ciegas, arnés, prompt, evaluación y análisis (`analyze_11.py`).
- Los 25 sandboxes terminados en `runs/` (iteraciones 1 y 2; 8 redes nuevas en la 2.ª, 17 STOP). NO hay que relanzar agentes.
- Resultados de T1-T3: `results_T1_cwru_test2_T2_haust_T3_aalen_6314.json`.

Pendiente:
1. Evaluar T4-T6 (solo cálculo, sin agentes):
   `cd experiments/11_generality && T2W_RUNS=runs T2W_TARGETS=T4_wust_roller,T5_sutstel,T6_mcc5_motor python3 eval_11.py`
   (tarda ~1 h; necesita los datos: `scripts/get_data.sh`). Si salió `results_T4_wust_roller_T5_sutstel_T6_mcc5_motor.json`, ya está.
2. `python3 analyze_11.py` -> tablas de H1-H4 con IC 95 % y `analysis.json`.
3. Escribir RESULTADOS.md y README.md del exp. 11, fila en el README principal y Parte VII del artículo (EN/ES).

Resultado provisional (T1-T3): IR y OR, con Opus y con Sonnet, cumplen H1-H4 frente a todos los rivales (incluido el
gradiente anclado con la mejor configuración elegida mirando la prueba). Bola: frente al prototipo en T1 y frente al
gradiente anclado en las máquinas nuevas la diferencia no es significativa.
