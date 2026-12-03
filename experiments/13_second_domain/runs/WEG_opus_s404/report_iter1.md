# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Healthy, BRB): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Healthy | BRB | VU | SE |
|---|---|---|---|---|
| Healthy | 5 | 0 | 0 | 0 |
| BRB | 0 | 1 | 0 | 0 |

## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)

- case 0: true BRB, load setting 75 %, predicted BRB, logits [0.00, 0.46, -100.00, -1.92], fundamental f1 = 60.00 Hz. Peaks: 35.88 Hz (0.598·f1, -33.6 dB), 52.75 Hz (0.879·f1, -34.1 dB), 57.62 Hz (0.960·f1, -29.4 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.0 dB), 63.50 Hz (1.058·f1, -39.2 dB), 79.12 Hz (1.319·f1, -38.7 dB), 84.25 Hz (1.404·f1, -38.0 dB), 108.00 Hz (1.800·f1, -38.7 dB), 120.00 Hz (2.000·f1, -18.2 dB)

- case 1: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -0.85, -100.00, -1.61], fundamental f1 = 60.00 Hz. Peaks: 23.12 Hz (0.385·f1, -37.7 dB), 35.75 Hz (0.596·f1, -37.4 dB), 37.62 Hz (0.627·f1, -40.5 dB), 57.62 Hz (0.960·f1, -31.5 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.0 dB), 84.12 Hz (1.402·f1, -38.6 dB), 92.50 Hz (1.542·f1, -38.8 dB), 120.00 Hz (2.000·f1, -22.1 dB), 179.75 Hz (2.996·f1, -35.1 dB)

- case 2: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -0.74, -100.00, -1.49], fundamental f1 = 60.00 Hz. Peaks: 35.00 Hz (0.583·f1, -32.4 dB), 55.62 Hz (0.927·f1, -41.8 dB), 57.62 Hz (0.960·f1, -31.2 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.0 dB), 63.38 Hz (1.056·f1, -41.2 dB), 84.88 Hz (1.415·f1, -34.9 dB), 120.00 Hz (2.000·f1, -15.8 dB), 122.25 Hz (2.038·f1, -41.3 dB), 179.88 Hz (2.998·f1, -35.4 dB)

- case 3: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -1.50, -100.00, -1.02], fundamental f1 = 60.00 Hz. Peaks: 3.25 Hz (0.054·f1, -40.8 dB), 35.12 Hz (0.585·f1, -31.4 dB), 57.62 Hz (0.960·f1, -31.7 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -30.1 dB), 84.88 Hz (1.415·f1, -39.5 dB), 120.00 Hz (2.000·f1, -15.6 dB), 122.50 Hz (2.042·f1, -41.0 dB), 175.62 Hz (2.927·f1, -40.6 dB), 179.75 Hz (2.996·f1, -37.0 dB)

- case 4: true Healthy, load setting 50 %, predicted Healthy, logits [0.00, -1.22, -100.00, -1.33], fundamental f1 = 60.00 Hz. Peaks: 35.00 Hz (0.583·f1, -32.5 dB), 57.62 Hz (0.960·f1, -31.7 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.0 dB), 74.75 Hz (1.246·f1, -37.9 dB), 76.25 Hz (1.271·f1, -37.7 dB), 84.88 Hz (1.415·f1, -37.6 dB), 101.12 Hz (1.685·f1, -37.3 dB), 112.25 Hz (1.871·f1, -38.9 dB), 120.00 Hz (2.000·f1, -19.5 dB)

- case 5: true Healthy, load setting 75 %, predicted Healthy, logits [0.00, -0.64, -100.00, -1.03], fundamental f1 = 60.00 Hz. Peaks: 35.62 Hz (0.594·f1, -35.9 dB), 54.50 Hz (0.908·f1, -40.0 dB), 57.62 Hz (0.960·f1, -32.0 dB), 60.00 Hz (1.000·f1, 0.0 dB), 62.38 Hz (1.040·f1, -31.2 dB), 69.75 Hz (1.163·f1, -37.8 dB), 81.75 Hz (1.363·f1, -35.4 dB), 110.00 Hz (1.833·f1, -38.9 dB), 120.00 Hz (2.000·f1, -21.6 dB), 179.88 Hz (2.998·f1, -35.8 dB)
