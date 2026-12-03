# Failure report: network `iter1` on the 6 cases

Balanced accuracy on these cases (classes present: Normal, B): 1.00

## Confusion matrix (rows = true, columns = predicted)

| | Normal | IR | B | OR |
|---|---|---|---|---|
| Normal | 5 | 0 | 0 | 0 |
| B | 0 | 0 | 1 | 0 |

Reference orders (multiples of shaft speed): BPFO=6.1851, BPFI=8.8149, BSF=2.7008, 2xBSF=5.4016, FTF=0.4123, 1x shaft=1.0000

## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)

- case 0: true B, 500 rpm, predicted B, logits [3.50, 0.99, 5.93, 2.53]. Envelope peaks: 3.50 Hz (0.420x shaft, 4.6x median), 7.00 Hz (0.840x shaft, 5.1x median), 8.25 Hz (0.990x shaft, 3.4x median), 13.75 Hz (1.650x shaft, 2.8x median), 16.50 Hz (1.980x shaft, 3.2x median), 41.75 Hz (5.010x shaft, 3.7x median), 43.00 Hz (5.160x shaft, 3.1x median), 50.00 Hz (6.000x shaft, 2.8x median), 51.25 Hz (6.150x shaft, 9.7x median), 93.50 Hz (11.220x shaft, 3.0x median)

- case 1: true Normal, 500 rpm, predicted Normal, logits [3.50, 1.41, 2.27, -0.04]. Envelope peaks: 3.00 Hz (0.360x shaft, 2.2x median), 13.75 Hz (1.650x shaft, 2.2x median), 18.00 Hz (2.160x shaft, 2.3x median), 31.75 Hz (3.810x shaft, 2.5x median), 33.25 Hz (3.990x shaft, 2.6x median), 40.00 Hz (4.800x shaft, 2.4x median), 48.75 Hz (5.850x shaft, 2.5x median), 73.25 Hz (8.790x shaft, 2.3x median), 76.50 Hz (9.180x shaft, 2.5x median), 87.00 Hz (10.440x shaft, 2.4x median)

- case 2: true Normal, 500 rpm, predicted Normal, logits [3.50, 1.70, 1.49, -0.12]. Envelope peaks: 10.25 Hz (1.230x shaft, 2.7x median), 18.25 Hz (2.190x shaft, 2.5x median), 23.00 Hz (2.760x shaft, 2.6x median), 25.00 Hz (3.000x shaft, 6.3x median), 30.00 Hz (3.600x shaft, 2.5x median), 58.25 Hz (6.990x shaft, 2.7x median), 65.75 Hz (7.890x shaft, 2.9x median), 83.50 Hz (10.020x shaft, 2.5x median), 91.75 Hz (11.010x shaft, 3.1x median), 93.00 Hz (11.160x shaft, 2.9x median)

- case 3: true Normal, 500 rpm, predicted Normal, logits [3.50, 2.13, 1.99, 0.14]. Envelope peaks: 8.25 Hz (0.990x shaft, 3.4x median), 25.00 Hz (3.000x shaft, 4.6x median), 28.00 Hz (3.360x shaft, 2.4x median), 29.25 Hz (3.510x shaft, 3.0x median), 54.25 Hz (6.510x shaft, 2.5x median), 58.25 Hz (6.990x shaft, 2.5x median), 59.75 Hz (7.170x shaft, 2.7x median), 68.00 Hz (8.160x shaft, 3.2x median), 73.50 Hz (8.820x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.5x median)

- case 4: true Normal, 500 rpm, predicted Normal, logits [3.50, 1.17, 2.39, -0.45]. Envelope peaks: 10.75 Hz (1.290x shaft, 2.2x median), 12.75 Hz (1.530x shaft, 2.1x median), 21.25 Hz (2.550x shaft, 2.1x median), 25.00 Hz (3.000x shaft, 2.3x median), 58.50 Hz (7.020x shaft, 2.1x median), 66.75 Hz (8.010x shaft, 2.2x median), 68.00 Hz (8.160x shaft, 2.5x median), 78.25 Hz (9.390x shaft, 2.4x median), 83.25 Hz (9.990x shaft, 2.0x median), 86.50 Hz (10.380x shaft, 2.0x median)

- case 5: true Normal, 500 rpm, predicted Normal, logits [3.50, 1.61, 2.41, 1.61]. Envelope peaks: 17.00 Hz (2.040x shaft, 2.3x median), 25.00 Hz (3.000x shaft, 4.2x median), 26.25 Hz (3.150x shaft, 2.6x median), 52.25 Hz (6.270x shaft, 3.3x median), 68.25 Hz (8.190x shaft, 2.3x median), 76.25 Hz (9.150x shaft, 2.9x median), 80.50 Hz (9.660x shaft, 2.7x median), 84.50 Hz (10.140x shaft, 2.6x median), 85.50 Hz (10.260x shaft, 2.4x median), 93.00 Hz (11.160x shaft, 2.8x median)
