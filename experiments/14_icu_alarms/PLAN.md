# Experimento 14 (plan, aún no preregistrado): tercer dominio, las falsas alarmas de los monitores de UCI

Estado: **plan de trabajo, 3 dic 2026.** No se ha leído ningún valor de señal. El protocolo con hipótesis se escribirá
y se subirá aparte, antes de ejecutar nada.

## Por qué este dominio (lo que se buscó y se encontró, 3 dic 2026)
Roberto pidió un tercer dominio con potencial de negocio y un reclamo social fuerte. Se buscaron candidatos (ECG,
sismos de los Campi Flegrei, fugas de agua) y se eligieron las falsas alarmas de arritmia en la UCI.

**El problema, con cifras publicadas:**
- Estudio de 31 días en 5 UCI de la UCSF (Drew et al., PLoS ONE 2014): el 88,8 % de 12 671 alarmas de arritmia
  revisadas eran falsas; 381 560 alarmas audibles, 187 por cama y día. Causas descritas: QRS de baja amplitud en algunas
  derivaciones, QRS anchos (bloqueo de rama, marcapasos), artefactos.
  <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4206416/>, <https://escholarship.org/uc/item/4fr9219w>
- Mismo estudio (Harris et al.): dos pacientes generaron 6940 alarmas de arritmia, el 55 %. Las falsas alarmas se
  concentran en pocos pacientes: ese es justo el caso de uso del arreglo con un solo error.
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC5403122>
- Fatiga de alarmas: el personal se desensibiliza, tarda más o las silencia, y se pierden alarmas reales.
  <https://nursing.unc.edu/news/modern-monitoring-systems-contribute-to-alarm-fatigue-in-hospitals>
- En una comparación de monitores comerciales con 205 horas de ECG sin arritmias, las falsas alarmas iban de 20 a 493
  según el monitor; la más común era la taquicardia ventricular (TV). <https://pmc.ncbi.nlm.nih.gov/articles/PMC11096657>

**Lo que ya existe (búsqueda del 3 dic 2026):**
- Mucho aprendizaje automático supervisado para reducir falsas alarmas de TV con VTaC. Lo más reciente:
  - "Certified AI Triage of ICU Alarms" (arXiv 2609.12365, sept 2026): en VTaC el 71 % de las alarmas de TV son falsas;
    suprime el 74,8 % de las falsas silenciando el 1,5 % de las reales, AUROC 0,953. <https://arxiv.org/pdf/2609.12365>
  - "Physics-Informed Deep Learning for False VT Alarm Reduction" (arXiv 2609.08992, sept 2026).
    <https://arxiv.org/pdf/2609.08992>
  - ML con rasgos de tiempo y frecuencia sobre VTaC (arXiv 2503.14621, 2025); aprendizaje contrastivo (Sci. Rep. 2022);
    PhysioNet/CinC Challenge 2015.
- LLM y ECG: diagnóstico sin ejemplos con recuperación de texto (Yu et al., ML4H 2023); ChatGPT generando código de
  extracción de rasgos (2023); síntesis de programas IoT (AutoIOT, GPIoT, 2025).
- **No se encontró** nada que escriba un detector desde la fisiología sin datos y lo **repare con un solo error** razonando,
  sin entrenar. Eso es lo nuevo; el problema de las falsas alarmas no lo es.

## Datos
- **VTaC v1.0** (PhysioNet, 10.13026/8hzz-1b53; MIT, NeurIPS 2023). Es la máquina de desarrollo, en el papel de CWRU.
  - 5037 alarmas de TV etiquetadas por expertos (1441 verdaderas, 28,6 %), de 2260 registros de pacientes, monitores de
    3 fabricantes, 3 hospitales de EE. UU.
  - 6 minutos por alarma (5 antes y 1 después), alarma en el segundo 300, a 250 Hz. Derivaciones de ECG más una o más
    señales de pulso (pletismografía o presión arterial).
  - Partición oficial: entrenamiento 4060, validación 495 y prueba 482.
  - Es de 2023: los LLM pueden conocer el artículo, aunque no los valores. Su partición de prueba no es limpia.
  - La v1.1 (sept 2026) añade más de 17 000 registros, pero sin etiquetar.
- **Noise Holter Database v1.0** (PhysioNet, 10.13026/8kac-hn03; **publicada el 17 nov 2026**, después de la fecha de
  corte). Es la prueba limpia.
  - 258 Holter de dos derivaciones y 6255 segmentos con calidad etiquetada por expertos: limpio, N1 (ruido pero QRS
    legibles) y N2 (ruido que tapa todo).
  - Latidos anotados (N, V, S…) y eventos: fibrilación auricular, TV, bloqueo AV y taquicardia supraventricular.
  - 200 o 256 Hz según el aparato. Ambulatorio, no de UCI, y sin señal de pulso.

## Escenario previsto (como los exp. 10-13)
1. **Red escrita desde la fisiología sin datos:** detección de QRS, latido ventricular (QRS ancho, morfología distinta),
   la regla de TV (5 o más latidos ventriculares seguidos por encima de 100 lpm), corroboración por el pulso (en una TV
   real la perfusión cae; si el pulso sigue normal, la alarma es sospechosa) y calidad de señal.
2. **Parte A:** esa red, sin datos, frente a modelos supervisados entrenados con VTaC, en la prueba limpia.
3. **Parte B, el titular:** llega **una** alarma falsa (o una TV perdida) más 5 casos bien resueltos; el LLM arregla la
   red razonando. Se prueba en VTaC (pacientes distintos) y en el Holter limpio. Rivales como siempre: gradiente anclado,
   CNN con los mismos casos, regla de libro; y, como referencia, los resultados publicados con miles de casos.

## Pegas conocidas
- Es un dispositivo médico: el mensaje es de investigación, no de producto. Para negocio habrá certificación por medio.
- Los rivales supervisados son fuertes y conocidos (AUROC 0,95 con miles de casos). No se espera ganarles con un caso,
  sino acercarse sin datos y arreglar en minutos.
- El Holter limpio no es de UCI ni tiene pulso: la prueba limpia mide la parte del ECG (TV frente a artefacto).
