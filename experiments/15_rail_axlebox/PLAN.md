# Experimento 15 (plan, aún no preregistrado): rodamientos de caja de grasa de tren

Estado: **plan, 3 dic 2026.** Elegido por Roberto entre los candidatos de `../DOMINIOS_CANDIDATOS.md`. Se busca un caso
de uso que funcione (la física de los rodamientos, ya demostrada en los exp. 01-12) y con alcance (la seguridad
ferroviaria).

## Por qué trenes
- La NTSB concluyó que el descarrilamiento de East Palestine (Ohio, 3 feb 2023), con vertido tóxico, lo causó un
  rodamiento de rueda que falló y se sobrecalentó. También dijo que los rodamientos sobrecalentados son una causa común de
  accidentes ferroviarios y que los detectores de vía no avisaron a tiempo. Norfolk Southern aceptó pagar 310 M$.
- Hoy la vigilancia de estos rodamientos es por temperatura (detectores de caja caliente, que avisan tarde) y por
  detectores acústicos de vía (TADS, RailBAM), de dos fabricantes y propietarios.
- Escenario del servicio:
  1. Una red escrita desde la física se despliega en un tren o banco nuevo.
  2. Llega un solo error confirmado en taller.
  3. El LLM arregla la red en minutos, sin entrenar.
  4. El arreglo vale para el resto de la flota.

## Datos (públicos; los de trenes reales en servicio son privados)
- **UPM-CITEF** (Centro de Investigación en Tecnología Ferroviaria, Universidad Politécnica de Madrid): banco de caja de
  grasa ferroviaria.
  - Rodamientos de rodillos a rótula FAG 22205E1KC3, a 40 kHz, con 3 acelerómetros.
  - Tres estudios: 2020 (rodillos, 4 profundidades, 200/350/500 rpm), 2021 (pista exterior + rodillos) y 2023 (pista
    exterior, interior o rodillos, 500 rpm).
  - Zenodo 3898942, 5084405 y 8241764. Anteriores a la fecha de corte: es la máquina de desarrollo.
- **BJTU-RAO** (Beijing Jiaotong): bogie de metro a escala 1:2 con averías en el rodamiento de la caja de grasa (352213,
  de rodillos cónicos de doble hilera, el tipo real de los ejes de tren).
  - Son 30 GB comprimidos: no caben ahora en el disco. Se deja para más adelante.
- **Pruebas limpias, publicadas después de junio de 2026:**
  - Rodamientos de rodillos cónicos de VIT (Zenodo 22109737, 26 ago 2026): el tipo de rodamiento de los ejes de tren.
  - Rodamientos de la transmisión eléctrica SEED de Hochschule Aalen (Mendeley jr979k6j4k, 12 oct 2026).

## Pasos
0. Viabilidad, solo en UPM-CITEF: llevar la red de rodamientos v1 (exp. 01-10), cambiando solo la geometría, y ver qué
   avería se le escapa en el banco ferroviario. Esa será el error que llega.
1. Protocolo preregistrado antes de tocar las pruebas limpias.
2. Prueba rápida con un sandbox, como siempre.
3. Lanzamiento, evaluación, resultados.
