# Failure report: network `iter1` on the 6 cases

All 6 cases are healthy (operator-confirmed). Correct: 6/6

| | Healthy | BRB | VU | SE |
|---|---|---|---|---|
| Healthy | 6 | 0 | 0 | 0 |

## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)

- case 0: true Healthy, speed 3000 rpm, predicted Healthy, logits [0.00, -0.69, -5.27, -1.49], fundamental f1 = 50.19 Hz. Peaks: 48.38 Hz (0.964·f1, -46.6 dB), 49.06 Hz (0.978·f1, -42.9 dB), 49.34 Hz (0.983·f1, -43.7 dB), 49.59 Hz (0.988·f1, -30.2 dB), 50.19 Hz (1.000·f1, 0.0 dB), 50.78 Hz (1.012·f1, -31.2 dB), 51.06 Hz (1.017·f1, -42.2 dB), 51.28 Hz (1.022·f1, -43.9 dB), 149.62 Hz (2.981·f1, -48.3 dB), 150.12 Hz (2.991·f1, -47.5 dB)

- case 1: true Healthy, speed 2000 rpm, predicted Healthy, logits [0.00, -0.46, -5.11, -3.67], fundamental f1 = 33.38 Hz. Peaks: 23.38 Hz (0.700·f1, -55.4 dB), 32.03 Hz (0.960·f1, -44.6 dB), 32.28 Hz (0.967·f1, -53.3 dB), 32.53 Hz (0.975·f1, -41.6 dB), 32.78 Hz (0.982·f1, -31.5 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.5 dB), 34.22 Hz (1.025·f1, -41.4 dB), 34.50 Hz (1.034·f1, -45.4 dB), 66.66 Hz (1.997·f1, -47.2 dB)

- case 2: true Healthy, speed 2000 rpm, predicted Healthy, logits [0.00, -0.29, -5.15, -4.18], fundamental f1 = 33.38 Hz. Peaks: 31.84 Hz (0.954·f1, -50.3 dB), 32.25 Hz (0.966·f1, -43.2 dB), 32.53 Hz (0.975·f1, -42.6 dB), 32.78 Hz (0.982·f1, -31.6 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -32.6 dB), 34.22 Hz (1.025·f1, -42.0 dB), 34.50 Hz (1.034·f1, -45.0 dB), 34.88 Hz (1.045·f1, -50.1 dB), 66.66 Hz (1.997·f1, -47.8 dB)

- case 3: true Healthy, speed 2000 rpm, predicted Healthy, logits [0.00, -0.42, -5.11, -4.09], fundamental f1 = 33.38 Hz. Peaks: 13.41 Hz (0.402·f1, -54.8 dB), 32.03 Hz (0.960·f1, -47.5 dB), 32.25 Hz (0.966·f1, -45.9 dB), 32.53 Hz (0.975·f1, -41.6 dB), 32.78 Hz (0.982·f1, -31.6 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.4 dB), 34.22 Hz (1.025·f1, -41.6 dB), 34.47 Hz (1.033·f1, -56.0 dB), 34.72 Hz (1.040·f1, -44.1 dB)

- case 4: true Healthy, speed 2000 rpm, predicted Healthy, logits [0.00, -0.40, -5.13, -3.97], fundamental f1 = 33.38 Hz. Peaks: 23.38 Hz (0.700·f1, -54.4 dB), 32.03 Hz (0.960·f1, -45.2 dB), 32.25 Hz (0.966·f1, -51.3 dB), 32.50 Hz (0.974·f1, -41.6 dB), 32.78 Hz (0.982·f1, -31.4 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.5 dB), 34.22 Hz (1.025·f1, -40.9 dB), 34.72 Hz (1.040·f1, -45.0 dB), 66.53 Hz (1.993·f1, -51.9 dB)

- case 5: true Healthy, speed 2000 rpm, predicted Healthy, logits [0.00, -0.42, -5.04, -4.00], fundamental f1 = 33.38 Hz. Peaks: 31.84 Hz (0.954·f1, -49.8 dB), 32.25 Hz (0.966·f1, -44.6 dB), 32.53 Hz (0.975·f1, -41.5 dB), 32.78 Hz (0.982·f1, -31.5 dB), 33.38 Hz (1.000·f1, 0.0 dB), 33.97 Hz (1.018·f1, -31.4 dB), 34.22 Hz (1.025·f1, -41.5 dB), 34.50 Hz (1.034·f1, -44.1 dB), 34.91 Hz (1.046·f1, -49.6 dB), 66.66 Hz (1.997·f1, -47.0 dB)
