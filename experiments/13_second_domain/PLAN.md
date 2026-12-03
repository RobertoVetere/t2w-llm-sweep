# Experimento 13 (plan, aún no preregistrado): un segundo dominio, la corriente del motor

Estado: **plan de trabajo, 3 dic 2026. El protocolo preregistrado está en `PROTOCOL.md`** (con `PROMPT_v1.md` y `PROMPT.md`). No se ha evaluado nada y de los conjuntos limpios solo se han leído sus páginas
de descripción. El protocolo con hipótesis se escribirá y se subirá aparte, antes de ejecutar.

## Por qué
Todo lo demostrado hasta el exp. 12 es con rodamientos (vibración y frecuencias de avería de una fórmula conocida). La
objeción más fuerte es: "funciona porque la física de un rodamiento es sencilla". Este experimento comprueba si el ciclo
entero (red escrita desde la física sin datos -> llega un error -> el LLM la arregla razonando -> el arreglo viaja a otras
máquinas) funciona **en otro dominio con otra física y otra señal**, sin cambiar el método.

## Dominio: análisis de la corriente del motor de inducción (MCSA)
Física distinta de la de los rodamientos, con firmas clásicas:
- **Barra rota del rotor:** bandas laterales en la corriente a (1 ± 2ks)·f (f, frecuencia de alimentación; s, deslizamiento).
- **Cortocircuito entre espiras del estátor:** desequilibrio entre las tres fases (secuencia inversa) y armónicos impares.
- **Excentricidad:** bandas a f ± k·fr (fr, frecuencia de giro del rotor).
- **Desequilibrio de tensión:** desequilibrio de corrientes sin las bandas de la barra rota.

## Datos
- **Máquina de desarrollo (papel de CWRU): MCC5-THU Motor** (Mendeley 10.17632/6s3dggj9mw; publicado en enero de 2026,
  antes de la fecha de corte; ya descargado). Motor de inducción de 2,2 kW, 2 pares de polos, alimentado por variador;
  corrientes de las tres fases en las columnas 7-9, 12,8 kHz, 90 s por fichero; también hay pulso de fase (velocidad) y par.
  Averías eléctricas: barra rota (3 barras quitadas), excentricidad estática (25 % y 50 % del entrehierro) y dinámica,
  cortocircuito en el estátor (corriente de fuga del 5 % y del 10 %), desequilibrio de tensión (4 % y 8 %), eje doblado.
  No se da el número de barras del rotor (no hace falta para la fórmula de la barra rota).
- **Máquinas limpias de prueba (publicadas después de junio de 2026):**
  - **LIMAN-C** (Mendeley 10.17632/kccmrf3864.1, 25 ago 2026): corrientes trifásicas; sano, barra rota, rodamiento y
    cortocircuito entre espiras, a varias cargas. Salvedad importante: cada clase viene de un grupo de motores distinto,
    así que clase y motor se confunden; habrá que tenerlo en cuenta en el diseño y en la lectura.
  - **Barra perforada en arranques directos** (Zenodo 24042759, 7 nov 2026): motor WEG de 1 CV, 2 polos, 28 barras, una
    barra perforada en pasos de 1 mm hasta romperla; 1650 arranques. Son transitorios: habría que usar el tramo final
    estable o tratarlo como prueba aparte de severidad.

## Pasos previstos
0. **Viabilidad, solo con MCC5:** comprobar que las firmas clásicas se ven en sus corrientes. El motor va con variador,
   que añade armónicos propios. Si no se ven, el dominio no sirve tal cual y se dice.
1. **Red escrita desde la física sin datos** para la corriente (el equivalente de v1), por un agente con prompt fijo.
2. **Arreglo con un solo error** (como los exp. 10-11): llega una ventana de una avería que la red no ve, más 5 sanas;
   bucle automático con Opus y con un segundo modelo; mismos rivales que el exp. 11 (gradiente anclado, prototipo, regla
   de libro, CNN).
3. **Evaluación** en MCC5 (prueba aparte) y en las máquinas limpias, con la regla de alarma del exp. 09.
4. Protocolo, prueba rápida, ejecución, resultados y artículo, como siempre.

## Riesgos conocidos
- El variador puede tapar las bandas de la barra rota a baja carga.
- En LIMAN-C clase = motor: un método podría acertar reconociendo el motor y no la avería.
- Puede que el LLM no lo haga tan bien como con los rodamientos. Si no sale, se publica igual: es el límite del método.
