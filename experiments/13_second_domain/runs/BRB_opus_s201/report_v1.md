# Failure report: network `v1` on the 6 cases

Balanced accuracy on these cases (classes present: Healthy, BRB): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Healthy | BRB | VU | SE |
|---|---|---|---|---|
| Healthy | 5 | 0 | 0 | 0 |
| BRB | 1 | 0 | 0 | 0 |

## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)

- case 0: true BRB, predicted Healthy, logits [0.00, -1000.00, -6.07, -0.48], fundamental f1 = 33.38 Hz. Peaks: 31.94 Hz (0.957·f1, -35.7 dB), 32.53 Hz (0.975·f1, -41.8 dB), 32.78 Hz (0.982·f1, -31.6 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.5 dB), 34.22 Hz (1.025·f1, -41.7 dB), 34.84 Hz (1.044·f1, -34.9 dB), 36.31 Hz (1.088·f1, -52.8 dB), 64.50 Hz (1.933·f1, -49.7 dB), 66.75 Hz (2.000·f1, -50.7 dB)

- case 1: true Healthy, predicted Healthy, logits [0.00, -1000.00, -5.15, -0.60], fundamental f1 = 33.38 Hz. Peaks: 23.38 Hz (0.700·f1, -56.1 dB), 32.03 Hz (0.960·f1, -43.9 dB), 32.53 Hz (0.975·f1, -41.5 dB), 32.78 Hz (0.982·f1, -31.5 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.5 dB), 34.22 Hz (1.025·f1, -41.5 dB), 34.50 Hz (1.034·f1, -46.9 dB), 34.72 Hz (1.040·f1, -46.4 dB), 66.66 Hz (1.997·f1, -49.2 dB)

- case 2: true Healthy, predicted Healthy, logits [0.00, -1000.00, -5.09, -0.62], fundamental f1 = 33.38 Hz. Peaks: 23.38 Hz (0.700·f1, -55.1 dB), 32.03 Hz (0.960·f1, -44.0 dB), 32.53 Hz (0.975·f1, -41.7 dB), 32.78 Hz (0.982·f1, -31.4 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.6 dB), 34.22 Hz (1.025·f1, -41.3 dB), 34.50 Hz (1.034·f1, -46.2 dB), 34.72 Hz (1.040·f1, -46.1 dB), 66.62 Hz (1.996·f1, -52.6 dB)

- case 3: true Healthy, predicted Healthy, logits [0.00, -1000.00, -5.15, -0.67], fundamental f1 = 33.38 Hz. Peaks: 31.84 Hz (0.954·f1, -50.3 dB), 32.25 Hz (0.966·f1, -43.2 dB), 32.53 Hz (0.975·f1, -42.6 dB), 32.78 Hz (0.982·f1, -31.6 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -32.6 dB), 34.22 Hz (1.025·f1, -42.0 dB), 34.50 Hz (1.034·f1, -45.0 dB), 34.88 Hz (1.045·f1, -50.1 dB), 66.66 Hz (1.997·f1, -47.8 dB)

- case 4: true Healthy, predicted Healthy, logits [0.00, -1000.00, -5.23, -0.49], fundamental f1 = 33.38 Hz. Peaks: 23.38 Hz (0.700·f1, -54.7 dB), 32.25 Hz (0.966·f1, -42.0 dB), 32.53 Hz (0.975·f1, -44.0 dB), 32.78 Hz (0.982·f1, -31.2 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.5 dB), 34.22 Hz (1.025·f1, -42.3 dB), 34.47 Hz (1.033·f1, -43.3 dB), 34.97 Hz (1.048·f1, -56.5 dB), 66.66 Hz (1.997·f1, -46.1 dB)

- case 5: true Healthy, predicted Healthy, logits [0.00, -1000.00, -5.19, -0.68], fundamental f1 = 33.38 Hz. Peaks: 30.78 Hz (0.922·f1, -55.2 dB), 32.25 Hz (0.966·f1, -44.6 dB), 32.53 Hz (0.975·f1, -41.3 dB), 32.78 Hz (0.982·f1, -31.6 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.3 dB), 34.22 Hz (1.025·f1, -41.9 dB), 34.50 Hz (1.034·f1, -43.9 dB), 34.91 Hz (1.046·f1, -49.4 dB), 66.69 Hz (1.998·f1, -46.8 dB)
