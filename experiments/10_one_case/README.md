# 10 · Arreglar el detector con UN solo caso

v1 está desplegada y ciega a las averías de bola. Llega **un** error (una ventana de bola que v1 no vio) más 5 ventanas
sanas. Un agente nuevo, con el prompt y las reglas del exp. 06, reescribe la red razonando. Se compara con el ajuste por
gradiente, una CNN y un parche de prototipo con exactamente lo mismo, en CWRU y en las cinco máquinas nuevas.

[PROTOCOL.md](PROTOCOL.md) · [PROMPT.md](PROMPT.md) · [harness10.py](harness10.py) · [eval_10.py](eval_10.py) ·
[**RESULTADOS.md**](RESULTADOS.md) · [runs/](runs) (sandboxes, redes y razonamiento de cada agente)

**Resultado (k = 1):** el LLM sube la detección de bolas en CWRU del 2 al 42 % sin tocar las demás clases (68,9 % frente al
34,7 % del gradiente, que olvida lo que v1 sabía). En las cinco máquinas nuevas gana a todos los métodos (57,7 % de media
frente a 35,7 % del gradiente y 48,0 % del prototipo); en HAUST-LDV, del 78,4 % de v1 al 95,8 %.
