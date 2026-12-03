# REASONING_v1: a current-signature classifier built from physics alone

`current_v1.py` has no trained weights. Every number comes from motor physics, the maths of the window/FFT, or noise statistics. The output is four logits: **Healthy = 0** (a constant reference) and one **margin in dB above a physical threshold** for each fault, divided by 6 dB. A fault wins only when its indicator goes over its threshold. When several go over, the one with the biggest margin in amplitude doublings wins.

## 1. Shared front end (`features`)

| Step | Physics / maths |
|---|---|
| Mean removal | A sensor DC offset carries no information about the machine. |
| Space vector (C = 3) `i = 2/3 (a + αb + α²c)` | Positive-sequence components show up at +f and negative-sequence ones at −f. All three fault signatures used here (cage sidebands, f ± f_r) are positive-sequence, so they are read on the + side. Using the space vector also averages the three phases (better SNR). With C = 1 the phase-A spectrum is used: it holds the same lines at the same levels relative to the fundamental. |
| Kaiser window, PSL = 70 dB, β = 0.12438·(70 + 6.3) = 9.49 (Kaiser–Kuo formula) | Fault lines sit 40–60 dB below the fundamental and only a few Hz from it. The sidelobes must stay 15 dB under healthy-level lines (−55 dB), which gives −70 dB. That is 25 dB under the lowest fault threshold. Kaiser gives close to the narrowest main lobe for that sidelobe level: first null at √(1 + (β/π)²) = 3.18 bins. |
| `RES_BINS` = 3.18 + 0.5 bins | The closest distance to the fundamental at which a line can be measured: outside the fundamental's main lobe, plus half a bin so the line's own peak is clear. In Hz this is 3.68/T: 3.7 Hz for a 1 s window, 0.9 Hz for a 4 s window. |
| Zero padding ×8 | The grid spacing is ≤ 1/(8T), so scalloping loss is < 0.1 dB. |
| Fundamental = largest peak in 10–75 Hz | Inverters run from about 15 Hz and grids at 50/60 Hz. The band adds a one-third margin below and 25 % above. With C = 3 both ±f are searched. If −f is larger, the phase rotation is reversed and the spectrum is mirrored. Parabolic interpolation on the log magnitude then refines the estimate (error far below 0.1 bin). |
| Everything in dB relative to the fundamental | This makes the output **invariant to the amplitude unit**. |
| Max-pool of ±0.25/T when reading a predicted line | Covers the error in the f estimate and small frequency wander. |
| Noise floor = median of the dB spectrum from DC to 2f (fundamental lobe excluded) | The band is much wider than the few lines inside it, so the median follows the broadband floor. It is tied to f because the floor is coloured near the fundamental. |
| Floor gate +10 dB | For Rayleigh noise, max/median over M ≈ 100 independent bins is √(2 ln M)/1.18, or 8.2 dB. 10 dB keeps noise maxima from passing as lines. |
| Slip range | Rated slip is quoted at base frequency. Under V/f control the slip frequency s·f at a given torque does not depend on f, so `s_max·f = 1.5 · rated_slip · max(f, 60 Hz)`. The factor 1.5 covers service factor (1.15–1.25) plus the rise in hot rotor resistance; slip scales with torque. The value is capped at 0.5, since breakdown slip is never exceeded in steady running. |

The true slip is never assumed. Each detector **scans the whole physically allowed slip range** and keeps the strongest consistent line pair.

## 2. Broken rotor bars (`brb_logit`, between the markers)

* **Signature.** A broken bar makes the cage asymmetric. The cage then carries a backward field at slip frequency, which induces a stator current at (1 − 2s)f. The torque and speed ripple at 2sf that follows creates a line at (1 + 2s)f. The offset 2sf is scanned from `RES_BINS/T` to 2·s_max·f.
  * The scan also stops one resolution width below the smallest possible f_r, so that f ± f_r lines (eccentricity, load) cannot be taken for cage sidebands. This only matters for many poles at low supply frequency.
* **Threshold, −45 dB (lower sideband relative to the fundamental).**
  * n broken bars out of R remove about n/R of the cage MMF as a backward component. Roughly half of it ends up at (1 − 2s)f; the speed ripple moves the rest to (1 + 2s)f. That gives I_lsb/I ≈ n/(2R) · I_rotor/I_stator.
  * For one bar, R = 28…60 and I_r/I_s ≈ 0.85 at rated load, this gives −36…−43 dB.
  * Healthy cages (casting porosity, spread in bar resistance, about 0.1–0.2 equivalent bars) sit at −50…−54 dB or lower. This agrees with the usual severity tables: "healthy" is ≥ 54 dB down and "cracked bar / high-resistance joint" is 42–48 dB down.
  * So −45 dB catches one bar even in a 60-bar rotor (2 dB margin) and stays 5–9 dB above healthy cages.
* **Upper line as confirmation.** Score = min(L, U + 12 dB). The upper line depends on inertia and is usually 0–10 dB below the lower one. Requiring it (with 12 dB of tolerance) rejects a lone noise spike, which has no symmetric partner.
* **Works with phase A alone.** Only one spectrum and its fundamental are needed.
* **Unobservable case.** If 2sf < 3.68/T (light load and/or a short window), the sidebands lie inside the fundamental's main lobe and no window of that length can resolve them. The logit then reads "no information" (−100) and the window is classed Healthy.

## 3. Voltage unbalance (`vu_logit`)

* **Signature.** The negative-sequence current I2/I1 = |I(−f)| / |I(+f)| of the space vector.
* **Threshold, I2/I1 = 6 % (−24.4 dB).**
  * The negative-sequence impedance of an induction motor is about its locked-rotor impedance. So I2/I1 ≈ VUF · I_locked/I_1 ≈ 6–7 × VUF at rated load. NEMA MG1 gives a current unbalance of 6–10 × the voltage unbalance.
  * NEMA derating starts at VUF = 1 %, which gives about 6 %.
  * The inherent winding asymmetry of a healthy motor gives 1–3 %, which stays below the threshold.
* **C = 1.** Symmetrical components do not exist, so the logit is fixed at −100 and never wins.

## 4. Static eccentricity (`se_logit`)

* **Signature.** The air-gap permeance is Λ ∝ 1/(1 − δs cos θ − δd cos(θ − ω_r t)).
  * Its second-order cross term δs·δd·cos θ·cos(θ − ω_r t) contains ½δsδd·cos(ω_r t). That term keeps the P pole pairs of the fundamental field, so it links the stator winding and produces current lines at **f ± f_r**, f_r = f(1 − s)/P.
  * Every real rotor has some inherent dynamic eccentricity (δd ≈ 10 %). Static eccentricity therefore shows up as **larger f ± f_r lines**.
  * These are amplitude/phase modulation of each phase current, so **SE can be seen in one phase**. The SE logit is kept active with C = 1. This is the physics exception allowed by the brief.
* **Scan.** f_r over [f(1 − s_max)/P, f/P]. The score is the average of the two lines in dB (amplitude modulation gives equal lines). If f − f_r is too close to DC (P = 1, where f − f_r = sf), the upper line is used alone.
* **Threshold, −48 dB.** Line level ≈ δsδd/2 · I_mag/I_1, with δd = 0.1 and I_mag/I_1 = 0.4 (rated) … 1 (no load):
  * healthy, δs ≤ 0.10 (manufacturing tolerance): −54…−46 dB;
  * fault, δs ≥ 0.30: −44…−36 dB.
  * −48 dB sits between these two groups: 6 dB above healthy rated-load values and 4 dB below a faulty rated-load value.
* **Why it is not confused with the other faults.** Cage faults give 2sf offsets. Voltage unbalance gives −f and 3f/5f content. Neither gives f ± f_r.

## 5. Known limits (from physics, not tuning)

* Cage sidebands below 3.7/T Hz cannot be resolved: very light load, or 1 s windows on large low-slip motors.
* With many poles at low inverter frequency, 2sf can equal f_r, so cage and eccentricity lines coincide and cannot be told apart without a speed measurement.
* Load oscillations and misalignment also raise f ± f_r and would be read as SE.
* For P = 1, static eccentricity also makes the per-phase inductances unequal, which can add some negative sequence. VU would then also rise, but usually stays under 6 %.
* The SE threshold depends on δd and on the magnetizing fraction, neither of which can be measured here. It is the least certain of the three thresholds.

## 6. Verification (synthetic only, from formulas)

`synth_test.py` and `stress.py` build three-phase currents from formulas, with random settings:

* P = 1–4, f = 15–60 Hz, V/f slip, N = 3200–12800;
* scale 10^±3, DC offsets, 5th/7th harmonics;
* inherent asymmetry: 2 % I2, −56 dB cage/eccentricity lines;
* noise at −70 and −50 dB;
* reversed phase order.

Results:

* Healthy, VU and SE: 100 % correct (C = 3).
* Cage fault (−38 dB lines): 90–95 %. Every miss is either 2sf below the resolution limit or a 2sf ≈ f_r overlap.
* C = 1: VU correctly never wins; cage fault and SE still detected.
* The output is the same for x and 10⁴·x, and is finite for an all-zero input.

The synthetic signals only check that the code does what the physics says. They do not show that the thresholds are right on real data.
