# 11 · ¿Se sostiene el resultado del caso único? Otras averías, otro LLM, rivales más fuertes

El exp. 10 mostró que con un solo error el LLM arregla el detector sin romperlo. Aquí se ataca ese resultado por todos los
lados a la vez: dos averías nuevas más (pista interior y pista exterior, quitando su detector de v1), un segundo LLM
(Claude Sonnet 5.5, además de Opus 5.5), un gradiente **anclado** que parte de la red desplegada y no cambia nada hasta que aprende (con 18
configuraciones, y la mejor elegida mirando la prueba), la regla de curtosis de libro como rival, e intervalos de
confianza del 95 %. 25 agentes nuevos, aislados del repositorio y de los datos mientras trabajaban.

[PROTOCOL.md](PROTOCOL.md) · [PROMPT.md](PROMPT.md) · [harness11.py](harness11.py) · [eval_11.py](eval_11.py) ·
[analyze_11.py](analyze_11.py) · [**RESULTADOS.md**](RESULTADOS.md) · [runs/](runs) (sandboxes, redes y razonamiento)

**Resultado:** en pista interior y pista exterior, con los dos LLM, se cumplen las cuatro hipótesis frente a todos los
rivales: la clase nueva sube 77-86 puntos sin tocar las demás, y el LLM gana en CWRU y en las cinco máquinas nuevas
(por ejemplo, IR: 66 % frente a 45-49 % de media en las máquinas nuevas). Sonnet da casi los mismos números que Opus.
En bola, el caso difícil, el LLM gana a todos en las máquinas nuevas (57,5-57,7 % frente a 51,3 % del mejor gradiente
anclado), pero en CWRU Opus no se separa del prototipo, y uno de los cinco agentes de Sonnet escribió una red que lo
llama todo "bola".
