# REASONING iter1

## What I observed

The analysis scripts are in `an/` (`env.py`, `fine.py`, `run.py`, `synth.py`).

1. **v1 cannot see the fault lines at railway speeds.** At 500 rpm the shaft frequency is 8.33 Hz, so FTF is 3.4 Hz, BSF is 22.5 Hz, 2xBSF is 45 Hz and BPFO is 51.5 Hz. v1 works on 0.5 s chunks, which gives 2 Hz resolution and a ±1.3 Hz Hann main lobe, and its spectrum grid starts at 5 Hz. The cage line is below the grid, and the fault lines blur into the 1x/3x shaft lines. At 200 rpm it gets worse. The averaged logits were all close to 0, so Normal (the constant 3.0) always won.
2. **Envelope spectra of the full 4 s window (0.25 Hz bins, peak divided by the median over 0.2–12 orders):**
   - Case 0 (roller fault): in the 6–12 kHz bands there is a clean series at **BPFO (9.8x median) and 2xBPFO (7.7x)**, measured at 6.165x and 12.315x, which is BPFO within the resolution. In the 2–6 kHz bands there is a **cage line FTF = 0.412x (7.1–7.7x)** with 2xFTF (4.3x) and a 2BSF–FTF sideband (3.7x). The 2xBSF and BSF lines themselves are weak (≤2.4x).
   - Healthy cases: every fault line stays at or below about 3.3x in all bands. The deterministic lines are 1x (up to 7.5x) and 3x (up to 6x). FTF is also strong in a healthy bearing (5–10x), but **only below about 2–3 kHz**. In bands at 2 kHz and above it stays at or below 2.4x.
   - Kurtosis does not help here. Two healthy windows have kurtosis of 53 and 60 (track impacts), and the faulty one has 12.
3. **Physics of the roller signature.** A damaged roller travels with the cage and passes through the load zone once per cage revolution, so its impacts are amplitude-modulated at FTF. A pattern that repeats once per cage revolution has lines at k·FTF, and NB·FTF = BPFO exactly. That is why a roller defect can show up as a "BPFO" series plus a cage line. An outer-race defect sits still in the load zone and produces impacts of constant amplitude, so it shows **no** FTF line. Case 0 follows the roller pattern: BPFO series plus a strong FTF line in an impact band.

## What I changed (iter1.py)

- **Whole 4 s window, one spectrum** (envelope at 3000 Hz, FFT over 4 s, 0.25 Hz bins). The 3000 Hz rate keeps 3xBPFI below the envelope Nyquist frequency up to about 2000 rpm. The line grid is built in Hz from `rpm × fault_orders()`, so it follows any geometry and speed.
- **Detector = peak / median of the envelope spectrum** (CFAR), replacing v1's mean/std z-score, which the strong deterministic shaft lines distort. For a Rayleigh noise magnitude, P(A > k·median) = exp(-(1.1774k)²/2). That gives **TAU = 4** as the Normal logit, which means about 1.5e-5 false alarms per bin. The background median is taken over [0.2x, highest line + 1x].
- **Tolerance** of ±1 % (slip) + 1 bin around each line.
- **Templates:** IR = BPFI, 2BPFI, BPFI±1x. B = 2BSF, BSF, 2BSF±FTF. OR = BPFO, 2BPFO, 3BPFO. Each class score is a weighted mean (weights 1 and 0.5, as in v1), and the best band is taken, as in v1.
- **Cage gate.** The cage line counts only in bands at or above 2 kHz (`CAGE_MIN_HZ`), because below that the axlebox response follows wheel/rail and cage-unbalance excitation even in a healthy bearing. g = clip((FTF ratio − 3)/(5 − 3), 0, 1): 3x median is the noise ceiling (about 2e-3 per bin) and 5x is certainly deterministic. Then OR logit = OR·(1−g) and B logit = max(B, OR·g). With no cage line, OR behaves exactly as before. IR is not affected.

## Results

| case | true | IR | B | OR | cage | logits N/IR/B/OR | pred |
|---|---|---|---|---|---|---|---|
| 0 | B | 1.81 | 2.33 | 8.74 | 7.71 | 4 / 1.81 / **8.74** / 0 | B |
| 1–5 | N | ≤2.30 | ≤2.25 | ≤2.77 | ≤2.37 | Normal 4 wins | Normal |

**All 6 expected correct** (balanced accuracy 1.0). The margins are clear: the healthy fault scores stay at or below 2.8 against TAU = 4, and the case 0 cage ratio is 7.7 against a full-gate value of 5.

## Checks on the classes with no field data

I added synthetic impact trains (a 7 kHz resonance) to the 5 healthy windows, at 200, 500, 1000 and 2000 rpm:
- **OR** (constant-amplitude impacts at BPFO): 40/40 correct. The cage gate does not take over a genuine OR fault.
- **IR** (BPFI with 1x modulation): 38/40 correct. The 2 misses are at 200 rpm, lowest amplitude.
- **B** (2BSF with FTF modulation): correct at 1000 and 2000 rpm. At 500 rpm it got 2/5 at the low amplitude and 5/5 at the higher one. At **200 rpm it got 0/10**: scores reach about 3.6 against TAU = 4. That is a sensitivity limit: at 200 rpm there are fewer impacts per second, so each line has less energy.
- The network also builds and runs with the SKF 6205 geometry at 200 to 2000 rpm.

## Known risks

- An OR fault that also shows a strong cage line in an impact band would be called B. In physical terms that is unlikely for a stationary defect.
- Sensitivity for B at the lowest speeds (about 200 rpm) is marginal.
- The constants 2 kHz, 3, 5 and TAU = 4 were chosen from statistics and physics, not tuned to these cases. CAGE_MIN_HZ = 2 kHz agrees with what the healthy windows show.
