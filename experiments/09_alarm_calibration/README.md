# 09 · Calibrar la alarma con la grabación sana de referencia

Exploratorio. Las redes de los exp. 06 y 08 no cambian; solo el umbral de alarma, que se fija con la línea base sana de
cada condición (percentil 95), igual para todos los métodos.

[PROTOCOL.md](PROTOCOL.md) · [eval_09.py](eval_09.py) · [**RESULTADOS.md**](RESULTADOS.md)

**Resultado:** las falsas alarmas del bucle bajan del 48 % al 7,6 % de media sin perder exactitud. Pero la regla también
arregla al gradiente: en HAUST-LDV la ventaja de lo escrito por el LLM pasa de 14 a 2,7 puntos. Con la regla, el LLM queda por
delante en las cinco máquinas, pero con ventaja clara solo en MCC5-THU (no limpia).
