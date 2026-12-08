# Experimento 19: ¿predicen las redes escritas por un LLM sus propios fallos?

Congelado antes de calcular ningún resultado nuevo y antes de lanzar ningún agente (8 dic 2026).

## Pregunta
Cada agente de los exp. 16 y 18 escribió, junto a su red, un `REASONING_iter1.md` con los riesgos que veía ("un tono de
engranaje dará falsas alarmas de bola", "una avería débil de pista interior se escapará"…). Lo escribió **antes** de que
nadie evaluara la red fuera de CWRU (git lo fecha). La literatura sobre autoevaluación de LLM es pesimista justo fuera
de la distribución. Aquí se mide si el *manual de fallos* que el autor deja escrito predice los fallos reales de su red
en máquinas que no ha visto.

## Material
- **Redes:** las 30 de los exp. 16 (20, pista interior) y 18 (10, bola), sin cambiar nada.
- **Máquinas:** T1-T6 (`machines.md`, solo hechos, ningún resultado). **Principal: T2-T6** (fuera de la distribución);
  T1 se informa aparte.
- **Verdad (`truth_19.py`):** para cada red y máquina, con las mismas reglas de evaluación que los exp. 16/18 (alarma
  calibrada en T2-T6), seis resultados binarios:
  1-3. *falla en c* (acierto en c < 50 %) para c = pista interior, bola, pista exterior (solo si la máquina tiene c);
  4. *falsas alarmas* (> 10 % de ventanas sanas con alarma);
  5. *pistas confundidas con bola* (> 20 % de ventanas de pista interior o exterior llamadas bola);
  6. *bola confundida con pistas* (> 20 % de ventanas de bola llamadas pista).
  El script guarda la verdad en `truth.json` sin imprimirla; nadie la mira hasta tener las predicciones.

## Predictores (Claude Opus 5.5, un agente por condición, de uno en uno, sin acceso a resultados ni al repositorio)
Las redes se anonimizan (`net_01`…`net_30`, orden al azar con semilla 19). Cada agente recibe `machines.md`, la lista de
los seis resultados y escribe, para cada red × máquina × resultado aplicable, una probabilidad entre 0 y 1.
- **A, autor:** recibe el `REASONING_iter1.md` de cada red.
- **B, barajado:** recibe los mismos textos, pero asignados a otra red (permutación fija, semilla 1919); no se le dice.
- **C, sin manual:** solo sabe qué tarea reparaba cada red (pista interior o bola); ningún texto del autor.

## Hipótesis (T2-T6; AUC de las probabilidades frente a la verdad, IC 95 % por remuestreo de redes)
- **G1.** AUC(A) > 0,5.
- **G2.** AUC(A) − AUC(C) > 0: el manual del autor aporta sobre lo que ya se deduce de la tarea y la máquina.
- **G3.** AUC(A) − AUC(B) > 0: el manual es específico de su red, no un aviso genérico.
G2 y G3 son las que cuentan. Descriptivo: Brier, resultados por tipo, T1.

## Límites declarados
Los predictores son el mismo modelo que los autores. 30 redes de dos tareas, una iteración. La traducción de riesgos a
probabilidades la hace un LLM (por eso las tres condiciones usan el mismo traductor). Se publica salga lo que salga.
