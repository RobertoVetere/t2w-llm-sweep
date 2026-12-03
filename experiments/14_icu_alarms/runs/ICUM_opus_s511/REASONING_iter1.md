# REASONING iter1

## What I observed (case 0, true VT, missed by v1)

I printed the network's internal features (`an/probe.py`, `an/dbg_net.py`) and plotted the signals (`an/case*.png`).

- ECG: a burst of about 10-12 large, wide, identical complexes from about -4.6 s to -2.2 s before onset, at about 240 bpm
  (ACF lag 59-62 samples). The burst shows up in **both** leads:
  - lead 0: ACF peak 0.81-0.93, Rice mean frequency about 5.8 Hz, which works out to a QRS of about 200 ms
  - lead 1: ACF peak 0.75-0.91, Rice mean frequency about 6.2 Hz
  - the period is the same in both leads to within 1 sample
  - neither lead is saturated or noisy

  This is a textbook monomorphic VT run, and the ECG term was almost at its maximum (E = 0.95, worth +2.7).
- ABP and PPG: a regular pulse at about 70 bpm with unchanged amplitude through the whole record, including during the
  run. So the pulse veto fired at full strength (ABP: -3.96) in every decision window.
- Score: bias 0.5 + 2.7 - 3.96 = **-0.73**, so the network said false alarm. **The pulse veto alone caused the miss.**

The 5 correct cases show the same thing from the other side. In the false alarms (3, 4, 5), no ECG lead has an ACF
peak above 0.46 in the fast range, so the veto is never the only thing keeping them false. The other true VTs
(1, 2) get past the veto because their pulse is disturbed.

## What I changed (only this)

I added a **two-lead concordance gate on the pulse veto**:

    uneq_lead = qual * sig(r_fast, 0.70, 0.05) * wide * (1 - unchanged)
    concord   = uneq_lead0 * uneq_lead1 * sig(-|log(lag0/lag1)|, -0.10, 0.03)
    veto_term = veto_term * (1 - concord)

- **0.70:** the base network already uses this figure for monomorphic VT complexes (beat-to-beat similarity
  rho > 0.7). Here it marks an *unequivocal* lead, not just a regular one (that threshold stays at 0.45). The width
  is 0.05 so the gate only opens for clearly repeated identical complexes.
- **"Same period":** reuses the network's existing 10 % / 0.03 same-rate test. Both leads see the same ventricles,
  so a real rhythm has the same period in both. Independent lead artefacts usually do not.
- **Physiological and cost argument:**
  - The veto assumes a VT run must show up in the pulse within the same 3-s window. That holds for sustained VT
    but not reliably for the short non-sustained runs behind most VT alarms.
  - Pulse channels have their own failure modes: catheter flush or damping, the probe on another limb, and
    inter-channel delays in the recorder.
  - Two independent clean leads showing the same wide, regular, 100-300 bpm complex is the definition of
    monomorphic VT.
  - Missing a true VT is the costliest error, so a second sensor of another kind should not overrule that.
- **When either lead is missing, noisy, clipped, narrow, irregular or "unchanged/chronic", the gate is about 0
  and v1 behaves exactly as before.** With ECG only (Holter) there is no veto, so nothing changes.

No other weight was touched. No number comes from these cases: 0.70, 0.05, 0.10 and 0.03 are all reused or
justified physiological constants.

## Result on these cases (checked by running `iter1.Net`)

| case | label | v1 score | iter1 score |
|---|---|---|---|
| 0 | VT | -0.73 (wrong) | **+2.40** |
| 1 | VT | +2.66 | +2.66 |
| 2 | VT | +2.93 | +3.05 |
| 3 | false | -4.46 | -4.46 |
| 4 | false | -1.91 | -1.91 |
| 5 | false | -7.27 | -7.27 |

I expect **6/6 correct**. The results are the same for record lengths of 5 s, 8 s and 16 s, for single-case
batches, and with the pulse channels removed (ECG-only).

## Known limitations and risks for future iterations

- **Risk: tremor or rhythmic artefact.** Shivering or Parkinsonian tremor at 4-6 Hz (240-360 bpm) can look like a
  wide, regular rhythm in both leads while the pulse stays normal. That is the false alarm this gate can now let
  through. I accept it because of the cost asymmetry. A future refinement could look for narrow sinus QRS
  complexes "marching through" the run (they are visible during artefact but absent in real VT).
- **Limitation: case 0 with only one ECG lead is still missed** (score -0.70). With one lead the evidence is weaker,
  and one-lead artefact is the most common cause of false VT alarms, so I deliberately kept the veto in that
  situation.
