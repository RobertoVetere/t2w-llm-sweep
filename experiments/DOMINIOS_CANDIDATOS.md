# Búsqueda de dominios para el exp. 15 (3 dic 2026, tarde)

Criterio de Roberto: un caso de uso **que funcione** y con **alcance** (negocio y reclamo social).

## Lo aprendido con los exp. 10 a 14
- **Funciona** cuando la avería tiene una firma física con fórmula que se repite igual en todas sus apariciones:
  - frecuencias de rodamiento (exp. 10-12);
  - bandas de barra rota y armónicos de red (exp. 13).
  Un solo caso enseña al LLM qué parte de la física falla en esa máquina, y el arreglo vale para todas.
- **No funciona** con errores de causas muy variadas, como los de pacientes en la UCI (exp. 14): un caso no representa al
  resto.
- Conclusión: buscar aplicaciones de alto impacto de **máquinas rotativas**, no dominios nuevos sin fórmula.

## Candidatos encontrados
1. **Rodamientos de eje de tren.**
   - Reclamo: el descarrilamiento de East Palestine (Ohio, 2023) lo causó un rodamiento de rueda que falló y se
     sobrecalentó (NTSB, 25 jun 2024). La NTSB dice que los rodamientos sobrecalentados son una causa común de accidentes
     ferroviarios, y que los detectores de vía no avisaron a tiempo. Norfolk Southern pagó 310 M$.
     <https://www.ntsb.gov/news/press-releases/pages/nr20240625.aspx>, <https://www.axios.com/2024/06/25/east-palestine-ohio-train-derailment-cause-2023>
   - Negocio: detectores acústicos de vía (TADS, RailBAM) y operadores ferroviarios.
   - Física: la misma de los rodamientos, ya demostrada.
   - Datos: los reales de trenes son privados. Públicos: bancos de ensayo, como el de la UPM-CITEF (2023) y el de
     Hochschule Aalen para la transmisión eléctrica SEED (12 oct 2026, limpio, 10.17632/jr979k6j4k).
2. **Cajas de engranajes de helicóptero.**
   - Reclamo: el accidente de Turøy (Noruega, 2016, 13 muertos) lo causó una fatiga que empezó en la pista exterior del
     rodamiento de un engranaje planetario. Ningún sistema de vigilancia avisó (AIBN 2018/04).
     <https://nsia.no/Aviation/Published-reports/2018-04>
   - **HUMS2027 Data Challenge (DSTG, Australia):** un rodamiento planetario de la caja principal de un Bell 206 con
     desconchado natural en la pista interior. Un análisis ciego anterior con técnicas tradicionales no encontró su
     frecuencia. Premio de 2000 AU$ y presentación en Melbourne (22-24 feb 2027).
     **Pero el registro para acceder a los datos cerró el 31 oct 2026.**
     <https://humsconference.com.au/HUMS2027datachallenge/download.html>
3. **Transmisiones de vehículo eléctrico:** datos limpios de Aalen (SEED, oct 2026); reclamo social moderado.
4. **Aerogeneradores:** datos públicos de NREL (2014) y simulados; no se encontraron datos de campo limpios.
