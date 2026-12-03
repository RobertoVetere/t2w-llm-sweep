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

## Piloto (3 dic 2026, hecho)
IR, semilla 111, iteración 1: 28 llamadas a herramientas en 12,5 min; `iter1.py` aceptada por la comprobación de reglas
(6 de 6 casos). El montaje funciona: el servidor respondió con `qwen3.8-27b`, las herramientas se ejecutaron y la
conversación terminó dentro del límite. Según la regla fijada arriba, se lanzan los 15 sandboxes.
En T1 (anotado para que conste, no decidía nada): 65,5 % (Opus 65,6 %, Sonnet 65,5 % en el mismo sorteo).

## Incidencia del piloto (no cambia ninguna red)
El registro del agente (`agent_iter1.log`) y la conversación (`transcript_iter1.jsonl`) se guardaban dentro del
sandbox, y en el piloto el agente leyó su propio registro (llamada 6). No contiene datos de los casos, pero un agente de la
iteración 2 podría leer la conversación completa de la iteración 1, algo que Opus y Sonnet no tuvieron (solo
`REASONING_iter1.md` y el informe). Desde ahora, registro y conversación se guardan fuera del sandbox (`QWEN_LOGDIR`) y se
copian al sandbox cuando terminan todas las iteraciones. En el sandbox del piloto se sacan del sandbox antes de su
iteración 2. Las llamadas a scripts que no existían (p. ej. `fix2.py`) devolvieron error y no tuvieron efecto.

## Incidencia en la primera tanda (3 dic 2026, no cambia ninguna red terminada)
El servidor de Modal tenía un límite de vida de 1 h (`timeout=3600`) y se apagó en plena tanda; los agentes en curso
reintentaron la petición y, mientras esperaban, el entorno de la sesión se reinició y los cortó. Terminados y conservados:
IR 111 (iteraciones 1 y 2), IR 112 e IR 114 (iteración 1). Cortados: IR 113, IR 115 y OR 131-133. Como en el exp. 11, se
borró todo lo que habían escrito y se repiten desde cero con los mismos casos y el mismo prompt. El servidor pasa a 24 h.
Los cortes de conexión (petición sin respuesta) se reintentan con la misma conversación: la respuesta cortada nunca
llega al agente.

## Incidencia de transporte (3 dic 2026, no cambia ninguna red terminada)
Con varias generaciones largas a la vez, Modal no devolvía algunas respuestas en la misma conexión: redirigía (HTTP 303)
o cortaba la conexión. El agente lo trataba como error y repetía la petición desde cero, y tras 6 intentos se habría
caído. Se pasa a pedir las respuestas en streaming (la conexión no queda en silencio mientras el modelo razona) y se
sigue reintentando con la misma conversación. Solo cambia el transporte: lo que ve el agente es lo mismo. Se paró la
tanda y los agentes sin terminar (IR 115, OR 131-133, B 101-105) se repiten desde cero con los mismos casos. Se conservan
los terminados: IR 111 (iteraciones 1 y 2), IR 112-114, OR 134 y OR 135 (iteración 1).

## Incidencias de la segunda tanda (3 dic 2026)
- La tanda se cortó al llegar al límite de 2 h de los procesos en segundo plano de la sesión. Cortados: B 102 y B 105
  (iteración 1; se repiten desde cero) e IR 114, OR 134 y OR 135 (iteración 2; se borró solo lo escrito durante la
  iteración 2, que no tocó ningún archivo de la 1, y se repite desde ahí).
- **Fallo del arnés:** B 101, B 103 y B 104 terminaron sin escribir `iter1.py` porque su último turno se cortó por longitud
  (`finish_reason = length`: 32 768 tokens de razonamiento en B 101 y B 104; el contexto de 131 072 tokens agotado en
  B 103) y el arnés trataba una respuesta sin acción como "terminado". Claude Code no para en ese caso. Ningún otro
  agente tuvo un turno cortado por longitud. Pendiente de corregir en el arnés (seguir tras un corte por longitud) y de
  repetir desde cero las cinco tareas B con el arnés corregido.
- Estado: iteraciones 1 aceptadas en IR 111-115 y OR 131-135 (10 de 10, 6 de 6 casos cada una); iteraciones 2 terminadas:
  IR 111 (STOP), IR 112 (STOP), IR 113 (aceptada).

## Cambio de plan: dos etapas (3 dic 2026, antes de evaluar ninguna red en T2-T6)
El protocolo de arriba incluía las 15 tareas. Se divide en dos etapas:
- **Primera etapa (esta): averías de pista**, IR 111-115 y OR 131-135, con las hipótesis H1-H4 tal como están definidas.
  IR 114, OR 134 y OR 135 se evalúan con su iteración 1: su iteración 2 se cortó (ver arriba) y no se repite en esta
  etapa. En el exp. 11, 12 de las 20 redes de pista de Opus y Sonnet se quedaron también en la iteración 1, porque el
  propio agente decidió parar (STOP); aquí es por el corte, y se declara.
- **Segunda etapa: averías de bola** (B 101-105), desde cero, con el arnés corregido para seguir tras un turno cortado
  por longitud. No se ha evaluado ninguna red de bola.
Las redes de pista ya estaban escritas y comprobadas (6 de 6 casos) antes de este cambio, y en T1 solo se habían mirado
las 10 redes de pista (anotado arriba, junto al piloto).
