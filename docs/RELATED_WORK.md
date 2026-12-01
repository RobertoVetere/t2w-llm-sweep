# Trabajo relacionado y posición de este proyecto

| Línea | Qué hace | Diferencia con t2w |
|---|---|---|
| **Weight-Space Programming** (Takehi, Teoh, Zhang, Khattab; MIT CSAIL, blog del 2 nov 2026) | GPT-6 Astra lee y escribe pesos sin gradientes: identifica qué aprendió una red, escribe redes pequeñas para juegos, repara una política a partir de un registro de fallo y elimina los bucles de razonamiento de Qwen3.5-0.8B editando el 0,016 % de sus pesos. | Es el trabajo más cercano y es anterior a nuestro experimento 04. Ellos mismos señalan que la edición **quita obstáculos pero no instala capacidades nuevas**. t2w estudia justo eso: **instalar una capacidad ausente a partir de unos pocos casos etiquetados**, en un bucle iterativo, con datos industriales reales, cambio de condiciones de operación y comparación directa contra el gradiente con exactamente los mismos ejemplos. |
| **Tracr** (Lindner et al., 2023) y compiladores de programas a pesos | Compilan programas simbólicos (RASP) a transformers. | Sirve para algoritmos, no para percepción con datos reales. Aquí el "compilador" es el conocimiento en lenguaje natural de un LLM. |
| **Hipernetworks y generación de pesos** (Text-to-LoRA, etc.) | Una red entrenada genera pesos a partir de una descripción. | Necesitan entrenar el generador. En t2w, el LLM es general y no se entrena para esto. |
| **Edición de modelos** (ROME, MEMIT) | Algoritmos fijos que cambian hechos concretos en un LLM. | El algoritmo es fijo y no razona; aquí cada edición se justifica con física y puede leerse en el código. |
| **Diagnóstico clásico de rodamientos** (Smith y Randall, MSSP 2015, sobre CWRU) | Análisis de envolvente, curtosis espectral y cepstrum aplicados a mano. | Es la referencia física. Ellos también encuentran que muchos fallos de bola de CWRU no se diagnostican por envolvente, y nuestras redes heredan ese límite. |
| **LLM + diagnóstico de fallos con retroalimentación** (p. ej. arXiv 2509.23113) | El LLM recibe correcciones en el prompt (aprendizaje en contexto), sin tocar pesos. | En t2w la corrección queda escrita en los pesos de una red pequeña desplegable, que después funciona sin el LLM. |

## Trabajos simultáneos (noviembre de 2026)

Publicados después de que este repositorio se hiciera público (5 de noviembre de 2026):

| Trabajo | Qué hace | Diferencia con t2w |
|---|---|---|
| Varam, Aminosharieh Najafi y Atienza (EPFL), *Mixed Signals: WSP for EEG and ECG*, arXiv:2611.13758 | Un LLM con 5 sujetos de práctica escribe clasificadores de EEG/ECG que igualan al gradiente con más sujetos. | Biomédico; t2w es monitorización industrial, con red desplegada, clase al 0 % y transferencia a otra máquina. |
| Li et al., *WeightCode*, arXiv:2611.25476 | Un LLM escribe programas que instalan capacidades nuevas en redes entrenadas (lenguaje, navegación, visión). | Sin sensores ni industria; no prueba transferencia entre sistemas físicos. |
| Rivadeneira Quintero, *Don't Train It, Write It*, arXiv:2611.28483 | Injerta algoritmos exactos en modelos de lenguaje sin cambiar el resto de salidas. | Es el terreno de nuestro repositorio hermano handwritten-weights. |
| Skianis y Likas, arXiv:2611.26841 | Escribe aprendizaje en contexto en los pesos e iguala al ajuste fino. | Modelos de lenguaje. |
| Li et al., *WeightLoop*, arXiv:2611.07319 | Convierte feedback experimental en correcciones de pesos de predictores científicos. | Otro dominio; sin comparación con el gradiente con los mismos casos. |
| Sato et al. (NTT), *Physics2Weight*, arXiv:2611.12954 | Escribe redes que resuelven EDP a partir de las ecuaciones. | EDP 1D, no diagnóstico. |
| Ahmed, arXiv:2611.08070 | Estudio escéptico: parte de la lectura de pesos se explica por aritmética local y conocimiento previo de datasets públicos. | Motiva nuestra prueba con HAUST-LDV, publicado después de la fecha de corte del LLM. |
