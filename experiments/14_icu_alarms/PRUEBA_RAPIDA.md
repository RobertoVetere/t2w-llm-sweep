# Exp. 14: pruebas rápidas (3 dic 2026)

## Parte A, paso 1: la red de fisiología sin datos (`icu_v1.py`)
Escrita por Opus 5.5 sin ver ningún dato. Comprobación preregistrada en la reserva de desarrollo (749 alarmas de VTaC):

| | Exactitud equilibrada | TV verdaderas confirmadas | Falsas alarmas suprimidas |
|---|---|---|---|
| v1, sin datos | 0,72 | 60 % | 83 % |

Pasa la comprobación (≥ 0,55), sin repetir. Su punto débil es la sensibilidad: deja pasar 4 de cada 10 TV verdaderas.

## Parte B, prueba rápida: el error es una falsa alarma confirmada. NO cumple el criterio
Opus, semilla 501, una iteración. Evaluado en las 730 alarmas de la reserva de los pacientes que no están en los casos.

| | TV confirmadas | Falsas suprimidas | Exactitud equilibrada |
|---|---|---|---|
| v1 | 59,7 % | 82,9 % | 0,713 |
| Arreglo con el error (iter1) | 49,5 % | 86,0 % | 0,678 |

- Criterio: suprimidas +5 puntos o más (se queda en +3,1) y sensibilidad sin bajar más de 5 (baja 10,2). No se cumple,
  y no se lanza el resto.
- **El diagnóstico del agente es bueno.** La falsa alarma era una racha corta de latidos anchos que terminó 4 s antes de la
  alarma, seguida de pulsos normales. Añadió un término "el ritmo con pulso se recuperó antes de la alarma".
- **Pero el arreglo generaliza mal y es peligroso:** pierde una de cada diez TV verdaderas. Es el error que más importa en
  este dominio.
- No se ha tocado la prueba T1 (partición oficial de VTaC) ni el Holter.

## Parte B v2, prueba rápida: el error es una TV verdadera no confirmada. NO cumple el criterio
Opus, semilla 511, una iteración. 733 alarmas de la reserva de pacientes que no están en los casos.

| | TV confirmadas | Falsas suprimidas | Exactitud equilibrada |
|---|---|---|---|
| v1 | 60,4 % | 82,9 % | 0,717 |
| Arreglo (iter1) | 60,4 % | 82,6 % | 0,715 |

- Criterio: sensibilidad +5 puntos o más. Se queda en +0,0, así que no se lanza el resto.
- **El diagnóstico del agente es correcto, pero el arreglo es demasiado estrecho.** La TV perdida tenía un pulso normal en la
  presión y en la pletismografía (una racha corta) y el veto del pulso la tumbaba. El agente desactiva el veto solo si
  las dos derivaciones muestran la misma TV limpia. Arregla su caso sin romper nada, pero casi ninguna otra TV perdida
  cumple esa condición.
- **Lectura de las dos pruebas rápidas del exp. 14:** en este dominio, un solo caso no representa la población de errores.
  - Las TV perdidas y las falsas alarmas tienen causas muy variadas.
  - En las máquinas, en cambio, una sola avería tiene una física que explica todas sus apariciones.
  - Con un caso, el LLM o arregla demasiado (prueba 1: pierde TV verdaderas) o demasiado poco (prueba 2: no cambia nada).
