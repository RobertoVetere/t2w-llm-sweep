# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Healthy, BRB): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Healthy | BRB | VU | SE |
|---|---|---|---|---|
| Healthy | 5 | 0 | 0 | 0 |
| BRB | 0 | 1 | 0 | 0 |

## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)

- case 0: true BRB, load setting 75 %, predicted BRB, logits [0.00, 0.18, -100.00, -2.27], fundamental f1 = 60.00 Hz. Peaks: 4.75 Hz (0.079·f1, -38.8 dB), 19.25 Hz (0.321·f1, -38.2 dB), 35.75 Hz (0.596·f1, -32.2 dB), 52.75 Hz (0.879·f1, -35.5 dB), 57.62 Hz (0.960·f1, -31.7 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -29.7 dB), 84.38 Hz (1.406·f1, -38.5 dB), 120.00 Hz (2.000·f1, -17.3 dB), 179.88 Hz (2.998·f1, -28.1 dB)

- case 1: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -1.67, -100.00, -1.87], fundamental f1 = 59.88 Hz. Peaks: 24.62 Hz (0.411·f1, -32.1 dB), 34.88 Hz (0.582·f1, -27.8 dB), 57.50 Hz (0.960·f1, -30.7 dB), 59.88 Hz (1.000·f1, 0.0 dB), 79.38 Hz (1.326·f1, -31.7 dB), 83.00 Hz (1.386·f1, -27.8 dB), 85.50 Hz (1.428·f1, -31.5 dB), 91.38 Hz (1.526·f1, -29.5 dB), 95.00 Hz (1.587·f1, -31.2 dB), 119.88 Hz (2.002·f1, -15.4 dB)

- case 2: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -0.69, -100.00, -1.08], fundamental f1 = 60.00 Hz. Peaks: 4.88 Hz (0.081·f1, -37.5 dB), 23.25 Hz (0.388·f1, -39.4 dB), 28.38 Hz (0.473·f1, -39.4 dB), 35.75 Hz (0.596·f1, -35.8 dB), 57.62 Hz (0.960·f1, -30.4 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.0 dB), 87.25 Hz (1.454·f1, -39.2 dB), 120.00 Hz (2.000·f1, -21.2 dB), 179.88 Hz (2.998·f1, -32.8 dB)

- case 3: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -1.07, -100.00, -1.16], fundamental f1 = 60.00 Hz. Peaks: 35.75 Hz (0.596·f1, -34.2 dB), 57.62 Hz (0.960·f1, -29.7 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.5 dB), 66.88 Hz (1.115·f1, -38.9 dB), 84.00 Hz (1.400·f1, -41.1 dB), 107.88 Hz (1.798·f1, -38.9 dB), 120.00 Hz (2.000·f1, -21.8 dB), 144.50 Hz (2.408·f1, -41.2 dB), 179.88 Hz (2.998·f1, -36.6 dB)

- case 4: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -1.38, -100.00, -1.38], fundamental f1 = 60.00 Hz. Peaks: 35.12 Hz (0.585·f1, -32.6 dB), 50.00 Hz (0.833·f1, -38.5 dB), 57.62 Hz (0.960·f1, -30.2 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -30.2 dB), 74.75 Hz (1.246·f1, -38.5 dB), 79.12 Hz (1.319·f1, -37.1 dB), 85.12 Hz (1.419·f1, -34.6 dB), 120.00 Hz (2.000·f1, -18.8 dB), 126.38 Hz (2.106·f1, -36.9 dB)

- case 5: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -0.35, -100.00, -2.11], fundamental f1 = 60.00 Hz. Peaks: 18.50 Hz (0.308·f1, -39.5 dB), 32.88 Hz (0.548·f1, -39.2 dB), 35.75 Hz (0.596·f1, -33.4 dB), 57.62 Hz (0.960·f1, -30.5 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -32.5 dB), 63.38 Hz (1.056·f1, -39.0 dB), 120.12 Hz (2.002·f1, -21.9 dB), 140.88 Hz (2.348·f1, -39.5 dB), 147.00 Hz (2.450·f1, -39.3 dB)
