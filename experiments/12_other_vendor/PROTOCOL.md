# Experimento 12: el arreglo con un solo caso, con un LLM de otro fabricante (Qwen3.8-27B)

Congelado antes de desplegar el modelo y antes de lanzar ningún agente.

## Pregunta
El exp. 11 usó dos LLM del mismo fabricante (Claude Opus 5.5 y Claude Sonnet 5.5). ¿Se repite el resultado con un modelo
abierto de otro fabricante y de un tamaño muy inferior?

## Qué se repite exactamente del exp. 11
- Tareas IR (semillas 111-115), OR (131-135) y B (101-105): 15 sandboxes, con **los mismos casos** (`harness11.case_idx`),
  la misma red desplegada de partida, el mismo `PROMPT.md` del exp. 11 (sin tocar ni una palabra; solo cambia la ruta del
  sandbox) y la misma comprobación de reglas (`harness11.check`). Como mucho 2 iteraciones; cada iteración, un agente nuevo
  sin memoria.
- Aislamiento: sandboxes fuera del repositorio (`/tmp/wsp12`); mientras trabajan los agentes, el repositorio y los datos
  se mueven a una ruta oculta (`../11_generality/hide.sh`). Es un aislamiento de buena fe, no criptográfico.
- Evaluación: la del exp. 11 (T1 sin calibrar; T2-T6 con la regla de alarma del exp. 09) y las mismas hipótesis H1-H4,
  ahora para Qwen. Los rivales reciben exactamente los mismos casos que en el exp. 11, así que se usan sus resultados
  ya publicados (`../11_generality/results_*.json`); solo se evalúan las redes nuevas.

## Qué cambia (y se declara como límite)
- **Modelo:** `Qwen/Qwen3.8-27B`, pesos BF16 completos (sin cuantizar), servido con vLLM (>= 0.17) en una GPU H100 de
  Modal (`nervo-kaggle/local/modal_qwen.py`), con los parsers de la receta oficial de vLLM (`qwen3_coder`, `qwen3`),
  razonamiento activado (valor por defecto) y el muestreo que recomienda Qwen para el modo con razonamiento
  (temperature 1.0, top_p 0.95, top_k 20). Contexto máximo 131 072 tokens.
- **Arnés:** Opus y Sonnet trabajaron como agentes de Claude Code. Qwen no tiene ese entorno, así que se le da uno
  mínimo con las mismas capacidades (`agent12.py`): `list_dir`, `read_file`, `write_file` y `run_python` (ejecuta un
  script de Python dentro del sandbox, 300 s como máximo, salida recortada a 8000 caracteres). Las rutas fuera del
  sandbox se rechazan. Como mucho 60 llamadas a herramientas por iteración; si se agotan, cuenta lo que haya escrito.
  La conversación completa se guarda en el sandbox (`transcript_iter*.jsonl`).

## Hipótesis (para cada tarea IR, OR, B, con Qwen)
H1-H4 exactamente como en el exp. 11 (PROTOCOL.md de `11_generality`).

## Prueba piloto y regla de continuación (fijada antes del piloto)
- Piloto: un sandbox (IR, semilla 111), una iteración, evaluación en T1.
- Decide **solo si el montaje funciona**: el servidor responde con el modelo pedido (se comprueba el campo `model` de la
  respuesta), las herramientas se ejecutan y la conversación termina dentro del límite. **No** decide según la exactitud.
- Si el montaje funciona, se lanzan los 15 sandboxes (el del piloto sigue con su iteración 2) y se publica todo, salga lo
  que salga. Si falla por el montaje (no por el modelo), se arregla, se documenta aquí y se repite el piloto.
- Si el modelo no consigue escribir una red válida, eso es un resultado del experimento, no un fallo del montaje.

## Coste previsto
Una H100 en Modal (unos 4 $/h); piloto unos 4 $, experimento completo unos 10-15 $, dentro del crédito mensual.
