# Experimento 20: réplica de "las redes predicen sus propios fallos" con redes nuevas, tres autores y dos predictores

Congelado antes de lanzar ningún predictor y de calcular ninguna verdad (8 dic 2026).

## Por qué
En el exp. 19, lo fijado de antemano dio un efecto pequeño (+0,03 de AUC global). Un análisis **posterior** mostró algo
más fuerte: dentro de cada máquina × tipo de fallo, el manual del autor ordena qué redes fallarán (AUC 0,75), y el
manual de otra red no (0,45). Este experimento convierte ese análisis en la hipótesis principal y lo pone a prueba con
material que nunca se ha usado para esto.

## Material
- **Redes nuevas:** las 35 finales de los exp. 11 (Claude Opus 5.5 y Sonnet 5.5) y 12 (Qwen3.8-27B): pista interior,
  pista exterior y bola. Tres autores de dos fabricantes. Manual = todos sus `REASONING_iter*.md` hasta la iteración final.
  Anonimizadas `net_01`… (semilla 20).
- Máquinas, resultados binarios y reglas de evaluación: idénticos al exp. 19 (`machines.md`, `truth_19.outcomes`).

## Predictores (de uno en uno, sin acceso a resultados ni al repositorio, repositorio oculto)
- Claude Opus 5.5: **A** (manual propio), **B** (manual de otra red, permutación con semilla 2020), **C** (solo la
  tarea).
- Claude Sonnet 5.5: **A** y **B** (otro predictor, para ver que no es cosa de un modelo concreto).
- Mismo prompt que el exp. 19. Las predicciones se guardan en git **antes** de calcular la verdad.

## Medida principal
AUC medio **dentro de cada máquina × resultado** (solo combinaciones con fallos y aciertos), en T2-T6; IC 95 % por
remuestreo de redes (2000). Secundaria: AUC global (como en el exp. 19).

## Hipótesis
- **K1.** Opus: A − B > 0 (el manual es específico de su red).
- **K2.** Opus: A − C > 0 (el manual aporta sobre la tarea).
- **K3.** Sonnet: A − B > 0 (lo mismo con otro predictor).
Se publica todo. Si K1 y K3 se cumplen, el resultado exploratorio del exp. 19 queda confirmado con redes de tres
autores distintos.

## Límites declarados
Los predictores son modelos de Anthropic (Qwen como predictor exigiría desplegar el servidor de pago en Modal: queda
para una segunda etapa). Las redes de Qwen se usan como autoras.
