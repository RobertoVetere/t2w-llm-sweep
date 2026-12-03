# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Healthy, BRB): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Healthy | BRB | VU | SE |
|---|---|---|---|---|
| Healthy | 5 | 0 | 0 | 0 |
| BRB | 1 | 0 | 0 | 0 |

## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)

- case 0: true BRB, load setting 50 %, predicted Healthy, logits [0.00, -0.55, -100.00, -1.67], fundamental f1 = 60.00 Hz. Peaks: 35.00 Hz (0.583·f1, -34.5 dB), 41.38 Hz (0.690·f1, -37.3 dB), 55.62 Hz (0.927·f1, -34.9 dB), 57.62 Hz (0.960·f1, -33.6 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -30.4 dB), 85.25 Hz (1.421·f1, -34.0 dB), 120.00 Hz (2.000·f1, -14.9 dB), 142.38 Hz (2.373·f1, -36.5 dB), 151.88 Hz (2.531·f1, -37.2 dB)

- case 1: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -1.06, -100.00, -1.75], fundamental f1 = 60.00 Hz. Peaks: 21.62 Hz (0.360·f1, -39.5 dB), 35.75 Hz (0.596·f1, -34.6 dB), 56.62 Hz (0.944·f1, -38.5 dB), 57.62 Hz (0.960·f1, -31.0 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -33.0 dB), 63.38 Hz (1.056·f1, -38.5 dB), 68.62 Hz (1.144·f1, -38.0 dB), 106.00 Hz (1.767·f1, -39.7 dB), 120.00 Hz (2.000·f1, -21.6 dB)

- case 2: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -1.25, -100.00, -1.97], fundamental f1 = 60.00 Hz. Peaks: 36.00 Hz (0.600·f1, -34.9 dB), 56.62 Hz (0.944·f1, -37.3 dB), 57.62 Hz (0.960·f1, -31.9 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -33.1 dB), 63.38 Hz (1.056·f1, -39.5 dB), 86.12 Hz (1.435·f1, -40.3 dB), 120.00 Hz (2.000·f1, -21.7 dB), 122.25 Hz (2.038·f1, -37.2 dB), 179.75 Hz (2.996·f1, -35.2 dB)

- case 3: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -1.57, -100.00, -1.86], fundamental f1 = 60.00 Hz. Peaks: 35.25 Hz (0.588·f1, -31.2 dB), 57.62 Hz (0.960·f1, -30.5 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.2 dB), 84.50 Hz (1.408·f1, -37.8 dB), 120.00 Hz (2.000·f1, -18.8 dB), 134.25 Hz (2.237·f1, -37.0 dB), 135.75 Hz (2.263·f1, -38.3 dB), 146.75 Hz (2.446·f1, -38.4 dB), 179.88 Hz (2.998·f1, -35.4 dB)

- case 4: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -0.57, -100.00, -1.69], fundamental f1 = 60.00 Hz. Peaks: 5.75 Hz (0.096·f1, -37.8 dB), 30.75 Hz (0.512·f1, -36.3 dB), 35.12 Hz (0.585·f1, -30.5 dB), 56.62 Hz (0.944·f1, -37.5 dB), 57.62 Hz (0.960·f1, -32.4 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.7 dB), 65.50 Hz (1.092·f1, -36.9 dB), 84.88 Hz (1.415·f1, -37.1 dB), 120.00 Hz (2.000·f1, -18.8 dB)

- case 5: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -0.21, -100.00, -3.18], fundamental f1 = 60.00 Hz. Peaks: 35.75 Hz (0.596·f1, -39.0 dB), 56.62 Hz (0.944·f1, -39.3 dB), 57.62 Hz (0.960·f1, -31.0 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -32.2 dB), 63.38 Hz (1.056·f1, -39.3 dB), 90.50 Hz (1.508·f1, -38.3 dB), 120.00 Hz (2.000·f1, -21.2 dB), 156.12 Hz (2.602·f1, -38.8 dB), 179.88 Hz (2.998·f1, -37.0 dB)
