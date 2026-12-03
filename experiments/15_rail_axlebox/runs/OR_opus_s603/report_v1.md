# Failure report: network `v1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, OR): 0.50

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| OR | 1 | 0 | 0 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true OR, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.02, 0.54]. Envelope peaks: 3.25 Hz (0.390x shaft, 2.6x median), 8.25 Hz (0.990x shaft, 2.8x median), 16.75 Hz (2.010x shaft, 2.2x median), 17.25 Hz (2.070x shaft, 2.3x median), 38.75 Hz (4.650x shaft, 2.2x median), 51.50 Hz (6.180x shaft, 9.1x median), 74.50 Hz (8.940x shaft, 2.5x median), 76.75 Hz (9.210x shaft, 3.1x median), 85.00 Hz (10.200x shaft, 2.4x median), 88.25 Hz (10.590x shaft, 2.2x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.03, 0.02]. Envelope peaks: 10.25 Hz (1.230x shaft, 2.7x median), 18.25 Hz (2.190x shaft, 2.5x median), 23.00 Hz (2.760x shaft, 2.6x median), 25.00 Hz (3.000x shaft, 6.3x median), 30.00 Hz (3.600x shaft, 2.5x median), 58.25 Hz (6.990x shaft, 2.7x median), 65.75 Hz (7.890x shaft, 2.9x median), 83.50 Hz (10.020x shaft, 2.5x median), 91.75 Hz (11.010x shaft, 3.1x median), 93.00 Hz (11.160x shaft, 2.9x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.04, 0.03]. Envelope peaks: 2.00 Hz (0.240x shaft, 2.6x median), 8.25 Hz (0.990x shaft, 3.8x median), 25.00 Hz (3.000x shaft, 2.7x median), 32.25 Hz (3.870x shaft, 3.4x median), 61.75 Hz (7.410x shaft, 2.6x median), 65.50 Hz (7.860x shaft, 3.4x median), 67.75 Hz (8.130x shaft, 2.5x median), 70.75 Hz (8.490x shaft, 2.6x median), 80.25 Hz (9.630x shaft, 2.8x median), 99.25 Hz (11.910x shaft, 2.5x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.03, 0.04, 0.03]. Envelope peaks: 8.25 Hz (0.990x shaft, 5.8x median), 23.75 Hz (2.850x shaft, 2.4x median), 33.00 Hz (3.960x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 3.2x median), 65.50 Hz (7.860x shaft, 2.3x median), 75.75 Hz (9.090x shaft, 2.9x median), 76.25 Hz (9.150x shaft, 3.0x median), 82.00 Hz (9.840x shaft, 2.6x median), 84.50 Hz (10.140x shaft, 2.3x median), 86.50 Hz (10.380x shaft, 2.4x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.02, 0.03, 0.02]. Envelope peaks: 8.25 Hz (0.990x shaft, 3.4x median), 25.00 Hz (3.000x shaft, 4.6x median), 28.00 Hz (3.360x shaft, 2.4x median), 29.25 Hz (3.510x shaft, 3.0x median), 54.25 Hz (6.510x shaft, 2.5x median), 58.25 Hz (6.990x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 2.7x median), 68.00 Hz (8.160x shaft, 3.2x median), 73.50 Hz (8.820x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.5x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [3.00, 0.03, 0.03, 0.04]. Envelope peaks: 10.75 Hz (1.290x shaft, 2.2x median), 12.75 Hz (1.530x shaft, 2.1x median), 21.25 Hz (2.550x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.3x median), 58.50 Hz (7.020x shaft, 2.1x median), 66.75 Hz (8.010x shaft, 2.2x median), 68.00 Hz (8.160x shaft, 2.5x median), 78.25 Hz (9.390x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.0x median), 86.50 Hz (10.380x shaft, 2.0x median)
