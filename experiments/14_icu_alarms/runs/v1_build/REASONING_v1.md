# REASONING_v1 — VT alarm verification written from physiology

`icu_v1.py` contains no learned weights. Every layer is a fixed filter, a gain-free measurement,
or a soft threshold (a sigmoid with centre *c* and width *w*), and its value comes from a physiological
or physical argument. The output is a log-odds score *S*, returned as logits `[-S/2, +S/2]`.
VT is confirmed when *S* > 0.

VT = ≥ 5 consecutive ventricular beats at > 100 bpm. Physically, that means a **new**, **fast**
(100–300 bpm), **regular** run of **wide** complexes, and it **changes the circulation**: the pulse
rises in rate, falls in amplitude, or both. Every block below tests one of these properties, and the
design puts that property in a form that does not depend on gain, baseline or device.

## 1. Filter bank (fixed Conv1d kernels)
| Stage | Value | Why |
|---|---|---|
| Baseline removal | subtract a 1-s moving average, twice | The MA's first zero is at 1 Hz, so (1−MA)² passes ≥ 1 Hz (rhythms ≥ 60 bpm, all QRS energy). It attenuates respiration/movement wander (0.1–0.5 Hz) to 2–13 %. |
| ECG low-pass | Hamming-windowed sinc, 35 Hz, 101 taps | QRS energy lies below 30–35 Hz (monitoring bandwidth 0.5–40 Hz). The transition band is ≈3.3·fs/101 = 8 Hz, so mains at 50/60 Hz falls in the stop band. |
| Pulse low-pass | same design, 8 Hz | A pulse wave at ≤ 300 bpm has its first harmonics below 10 Hz. Anything above that is noise or catheter ringing. |
| Edges | replicate padding | Zero padding would create a step that looks like a beat. |

## 2. Windows aligned to the alarm
- **3 s length**: at 100 bpm, 5 beats last 3 s (at 150 bpm, 2 s). A 3-s window therefore holds the shortest qualifying run and also two cycles of a 40-bpm rhythm (lag 1.5 s).
- **0.5 s step**: smaller than half the shortest run, so a run always fits fully inside some window.
- **Decision span**: windows ending 0–4 s before onset, covering the last 7 s. A monitor needs about 5 beats plus a few seconds of confirmation, so the triggering episode lies in that span. The final score is the **maximum** over these windows: VT in any of them is enough (logical OR).

## 3. Gain-free measurements per window
- **Normalised autocorrelation r(lag)** (FFT, unbiased, r(0)=1). For a rhythm whose successive complexes have similarity ρ, r ≈ ρ at the period. *r_fast* is the best local maximum (peak over ±12 ms) at lags 0.2–0.6 s (100–300 bpm). *r_slow* is the same at lags 0.6–1.5 s (40–100 bpm). Monomorphic VT has ρ > 0.7, while polymorphic VT, artefact and noise have ρ < 0.3, so the **regularity threshold is 0.45, width 0.08**. "Clearly no fast rhythm" is r_fast < **0.30**.
- **Rice mean frequency f_m = √(E[x′²]/E[x²])/2π** of the band-passed ECG. This measures QRS width without delineating beats. A QRS is a biphasic deflection (the activation front approaches and then leaves the electrode), modelled as a Gaussian derivative of std s. Its spectrum ∝ ω²e^{−ω²s²} gives f_m = √1.5/(2πs). Its visible duration D ≈ 6s, so **f_m = 1.17/D**.
  - Clinical wide-QRS limit 120 ms → **9.7 Hz**. Narrow QRS (80–100 ms) → 11.7–14.6 Hz. Ventricular complexes (140–200 ms) → 5.8–8.4 Hz. Sine-wave VT at 300 bpm → about 5 Hz.
  - Width of the soft threshold: df_m/dD at 120 ms × ±15 ms (inter-observer QRS uncertainty) = **1.2 Hz**.
  - P/T waves barely move f_m, because their slopes are about 10× smaller than QRS slopes.
- **Relative amplitude**: 5–95 % range of the window divided by the median of the same quantity over the whole record. This compares the patient with themself, so gain, baseline and device drop out. The 5 % trim (150 ms per window) means one spike cannot set the amplitude.
- **Rail fraction**: share of raw samples within 0.2 % of the window's extremes. This detects ADC clipping.

## 4. ECG lead quality (weights the leads)
| Test | Threshold | Argument |
|---|---|---|
| EMG / HF noise | f_m < **18 Hz** (w 1.5) | The narrowest adult QRS (~65 ms) gives 1.17/0.065 = 18 Hz. White noise in 1–35 Hz gives 35/√3 = 20 Hz. Nothing cardiac has a higher mean frequency. |
| Lead-off / flat | amplitude ratio > **0.10** (w 0.03) | A real QRS does not shrink 10-fold within seconds. VT complexes are usually larger than sinus ones. |
| Absurd jump | ratio < **8** (w 1.5) | VT raises ECG amplitude by 1.5–3×, so 8× in 3 s is movement or electrode artefact. |
| Saturation | rail fraction < **5 %** (w 1 %) | A smooth cardiac wave touches its extreme for 1–3 samples (< 0.5 %). 5 % means ≥ 150 ms flat at the rail. |
| Availability | channel not identically 0 | Interface definition. |

## 5. ECG evidence
- Per lead: **VT_lead = P(fast & regular) · P(wide) · (1 − P(unchanged))**. This is a soft AND of the definition's conditions.
- **Unchanged-rhythm gate (novelty)**: an alarm marks a change. If the record is long enough, its earliest window ends ≥ 7 s before onset, outside the decision span. If that window already shows a fast, regular, wide rhythm whose period matches the current one to within **10 %** (|log ratio| < 0.10, w 0.03), the rhythm is pre-existing: bundle-branch block or aberrant sinus/atrial tachycardia, or a paced rhythm. The 10 % comes from the fact that sinus and atrial tachycardias drift a few % in 10 s, while VT onset changes the rate abruptly. This gate is a multiplication, so it adds no free weight.
- Leads are averaged with quality weights: **E** ∈ [0, 1]. Both leads must agree, because artefact usually corrupts one lead. A pseudo-weight of 1e-3 sends E to 0 when no lead is readable: unreadable ECG is treated as artefact, the most common cause of false VT alarms.
- Score term **6·(E − 0.5)**: one clean lead fully in VT gives +3 (odds 20:1), and a clean non-VT lead gives −3. E = 0.5 is the neutral point.
- **Contradiction −2 · P(clean lead shows a regular slow narrow rhythm)**: this is the classic artefact-in-one-lead case. The weight 2 is smaller than the ECG term, so it breaks ties rather than overruling the ECG.

## 6. Pulse channels (PPG = ch2, ABP = ch3)
The heart and the arteries must agree. VT shortens diastolic filling and removes AV synchrony, so the pulse either follows the fast rate or loses amplitude.
- **Veto**: −4 for ABP, −3 for PPG (the larger one applies, so the two do not double count). It fires when the channel shows a **regular slow** pulse (r_slow > **0.55**, r_fast < 0.30) with **preserved amplitude** (ratio > **0.5**, w 0.1) inside the window. Ventricles cannot beat above 100/min while the arteries receive a normal pulse below 100/min. ABP is a direct pressure measurement (odds 1:55). PPG is more prone to motion and vasoconstriction, so it gets one unit less. The regularity threshold is 0.55 rather than 0.45 because pulse waves are smooth, which makes their autocorrelation broad.
- **Collapse**: +2 for ABP, +1 for PPG. It fires when the amplitude ratio falls below **0.35** (w 0.08) *and* the channel was a regular pulse over most of the record. This is the haemodynamically unstable or pulseless VT case. The ">½ fall" figure comes from the stroke-volume loss at VT rates. PPG gets less weight because a moving finger probe also drops its amplitude.
- When a channel is missing, its terms are 0, so an ECG-only Holter falls back to the ECG evidence.

## 7. Bias (prior + cost)
- Prior: about 1 in 4 bedside VT alarms is true (ICU alarm audits), so log(1/3) = −1.1.
- Cost: missing a true VT is about 5× worse than keeping a false alarm (the same ratio as the PhysioNet/CinC-2015 scoring rule). The Bayes threshold shifts by +log 5 = +1.6.
- Bias = **+0.5**. With nothing but ECG, VT is declared when E > about 0.42.

## 8. Checks done (synthetic only, `synth_test.py`, `edge_test.py`)
The signals come from formulas: a Gaussian-wave ECG model and a pulse-wave model, with random gain, offset and channel removal. Nothing was fitted to them. They only check that each block does what its physics says.
- **Passed**: sustained/pulseless/Holter/noisy VT at N = 1250, 2500 and 4000 is 100 % correct, and so are sinus, sinus tachycardia, slow BBB, motion bursts, rhythmic 2.5–5 Hz motion in one lead, EMG, low amplitude and saturation (overall 96–97 %). Polymorphic VT, VT after a slow-BBB baseline and perfusing VT are correct. A 5-beat run at 150 bpm is correct in 90 % of cases.
- **Invariance**: the output is identical under per-channel gain ×0.05–×30 plus offsets.
- **Speed**: a 64×4×4000 batch takes ≈0.3 s on CPU.

## 9. Known limitations (by design)
- **Wide-QRS tachycardia in a 5-s record** (no baseline window): it is indistinguishable from VT with these features and will be called VT. This is the safe error.
- **VT that already filled the earliest window at the same rate** (i.e. running unchanged for more than about 13 s before onset) is treated as a pre-existing rhythm and suppressed. This follows from the assumption that the record ends at the alarm onset. If a recorder's onsets lag the VT start by more than about 7 s, this gate should be removed.
- AV dissociation, fusion/capture beats and QRS axis are not used (they need beat-level delineation).
- **Periodic artefact at 100–300/min with wide-looking waves in both leads** (e.g. CPR at 100–120/min) looks like VT unless a pulse channel vetoes it.
- The synthetic results show internal consistency only. They are not a measure of accuracy on real alarms.
