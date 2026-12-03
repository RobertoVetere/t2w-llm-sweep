# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Healthy, BRB): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Healthy | BRB | VU | SE |
|---|---|---|---|---|
| Healthy | 5 | 0 | 0 | 0 |
| BRB | 0 | 1 | 0 | 0 |

## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)

- case 0: true BRB, load setting 75 %, predicted BRB, logits [0.00, 0.69, -100.00, -1.23], fundamental f1 = 60.00 Hz. Peaks: 22.00 Hz (0.367·f1, -39.8 dB), 35.88 Hz (0.598·f1, -31.2 dB), 52.88 Hz (0.881·f1, -33.0 dB), 57.62 Hz (0.960·f1, -30.6 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -30.3 dB), 84.00 Hz (1.400·f1, -35.0 dB), 120.00 Hz (2.000·f1, -17.7 dB), 123.62 Hz (2.060·f1, -38.5 dB), 133.12 Hz (2.219·f1, -40.7 dB)

- case 1: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -2.40, -100.00, -1.19], fundamental f1 = 60.00 Hz. Peaks: 35.88 Hz (0.598·f1, -35.8 dB), 57.62 Hz (0.960·f1, -32.6 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -32.5 dB), 66.50 Hz (1.108·f1, -37.8 dB), 84.38 Hz (1.406·f1, -37.5 dB), 98.75 Hz (1.646·f1, -37.4 dB), 120.00 Hz (2.000·f1, -22.2 dB), 144.38 Hz (2.406·f1, -38.9 dB), 155.25 Hz (2.587·f1, -38.4 dB)

- case 2: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -0.78, -100.00, -2.00], fundamental f1 = 60.00 Hz. Peaks: 7.75 Hz (0.129·f1, -40.8 dB), 17.12 Hz (0.285·f1, -39.5 dB), 26.12 Hz (0.435·f1, -38.2 dB), 35.00 Hz (0.583·f1, -31.6 dB), 57.62 Hz (0.960·f1, -31.6 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.8 dB), 85.38 Hz (1.423·f1, -33.9 dB), 120.00 Hz (2.000·f1, -19.7 dB), 179.88 Hz (2.998·f1, -37.2 dB)

- case 3: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -0.81, -100.00, -0.96], fundamental f1 = 60.00 Hz. Peaks: 35.12 Hz (0.585·f1, -31.7 dB), 57.62 Hz (0.960·f1, -30.7 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.4 dB), 65.38 Hz (1.090·f1, -37.7 dB), 82.00 Hz (1.367·f1, -38.3 dB), 85.00 Hz (1.417·f1, -38.3 dB), 120.00 Hz (2.000·f1, -19.2 dB), 122.50 Hz (2.042·f1, -38.2 dB), 148.88 Hz (2.481·f1, -37.5 dB)

- case 4: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -0.78, -100.00, -1.67], fundamental f1 = 60.00 Hz. Peaks: 35.75 Hz (0.596·f1, -32.8 dB), 57.62 Hz (0.960·f1, -30.4 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -32.4 dB), 63.38 Hz (1.056·f1, -39.9 dB), 84.00 Hz (1.400·f1, -36.7 dB), 99.50 Hz (1.658·f1, -38.9 dB), 120.00 Hz (2.000·f1, -22.2 dB), 161.12 Hz (2.685·f1, -39.7 dB), 179.88 Hz (2.998·f1, -37.7 dB)

- case 5: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -1.50, -100.00, -1.02], fundamental f1 = 60.00 Hz. Peaks: 3.25 Hz (0.054·f1, -40.8 dB), 35.12 Hz (0.585·f1, -31.4 dB), 57.62 Hz (0.960·f1, -31.7 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -30.1 dB), 84.88 Hz (1.415·f1, -39.5 dB), 120.00 Hz (2.000·f1, -15.6 dB), 122.50 Hz (2.042·f1, -41.0 dB), 175.62 Hz (2.927·f1, -40.6 dB), 179.75 Hz (2.996·f1, -37.0 dB)
