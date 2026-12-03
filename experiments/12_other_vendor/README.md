# 12 · El arreglo con un solo error, con un modelo abierto de otro fabricante (Qwen3.8-27B)

El exp. 11 usó dos LLM de Anthropic. Aquí se repite su parte de averías de pista con **Qwen3.8-27B** (Alibaba, abierto,
pesos completos en una sola GPU): mismos casos, mismo prompt palabra por palabra, mismas reglas, misma evaluación y mismos
rivales. Protocolo guardado antes de desplegar el modelo.

[PROTOCOL.md](PROTOCOL.md) · [agent12.py](agent12.py) (arnés mínimo: listar, leer, escribir, ejecutar Python) ·
[harness12.py](harness12.py) · [eval_12.py](eval_12.py) · [analyze_12.py](analyze_12.py) · [**RESULTADOS.md**](RESULTADOS.md) ·
[runs/](runs) (sandboxes, redes, razonamiento y conversaciones completas)

**Resultado (primera etapa, averías de pista):** se cumplen H1-H4 frente a todos los rivales, con todos los IC 95 % por
encima de 0. Qwen saca 66,1 % (IR) y 57,9 % (OR) en CWRU, y 66,2 % y 59,1 % de media en las cinco máquinas nuevas, a
menos de un punto de Opus y Sonnet salvo en OR sobre CWRU. La bola queda para la segunda etapa.

Servidor: `RobertoVetere/nervo-kaggle`, `local/modal_qwen.py` (vLLM 0.34, Modal, H100).
