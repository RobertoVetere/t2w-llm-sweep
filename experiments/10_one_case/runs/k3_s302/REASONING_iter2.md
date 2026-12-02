# REASONING iter2

## What I observed (scripts: analyze4.py ... analyze8.py, eval2.py)
- iter1 got 7/8. The only miss is #2 (7-mil ball fault): B = 2.86 < TAU, from kappa = 2.40 in the
  10-16 kHz band. iter1 sets the alarm crossing at kappa = 2.52 (burst duty cycle d = 0.5), so
  #2 fell just short.
- Is #2's kappa real or a fluke? It **persists**. In 8 sub-windows of the 10-16 kHz band, #2 has
  kurtosis 1.0-4.9 in every one. Healthy windows stay between 0.0 and 1.3. In 1 kHz sub-bands #2
  peaks at 11-12 kHz (2.5) and healthy windows stay near 0 there. So these are repeated impacts
  that excite a high-frequency resonance, not one transient.
- #2 has **no ball lines at all**: the 10-16 kHz envelope gives z of about 0 at FTF, BSF, 2xBSF,
  4xBSF and 2xBSF-FTF. BSF-FTF = 1.96x lands on the 2x shaft line, which every case has. The
  envelope autocorrelation shows no peak at the ball-impact period either. So the only scale-free
  evidence is impulsiveness, and no spectral feature can be added for it.
- Healthy windows carry kappa 0.3-0.74 in 10-16 kHz. Part of it fades in sub-windows shorter
  than a shaft revolution, which points to slow (shaft-rate) amplitude modulation, a
  non-impulsive mechanism.
- Rejected alternatives:
  - Kurtosis inside sub-windows the length of the ball-impact period (removes slow modulation):
    it kills the evidence in #0 and #1, because their impacts are sparse and clustered.
  - Median kurtosis per cage revolution (requires impacts in every revolution): same problem,
    #0 and #1 fall from 6-10 to about 1.2-1.6, right at the alarm level.
  - Narrower (kurtogram) bands: they do not raise #2 above its 10-16 kHz value.

## What I changed and why (`iter2.py`)
- The architecture, IR, OR and Normal logits are identical to iter1 and v1. The B logit is still
  max(v1 ball lines, ZC * min(1, kappa_max / KAPPA0)).
- The only change is where the impulsiveness evidence crosses TAU. It is now set by a physical
  bound on how much kurtosis a machine can produce **without impacts**. Gaussian broadband
  vibration amplitude-modulated by the shaft, a(t) = 1 + m cos(wt), has
  kappa_AM(m) = 3(1 + 3m^2 + 3m^4/8)/(1 + m^2/2)^2 - 3.
- M_SHAFT = 0.5 is taken as the strongest shaft modulation of a sound machine: a 3:1 amplitude
  swing, about 9.5 dB in power, per revolution. This is the one threshold chosen by inspection.
  It gives KAPPA_ALARM = kappa_AM(0.5) = 1.20, and KAPPA0 = KAPPA_ALARM * ZC / TAU = 1.43, so the
  B evidence equals TAU exactly at KAPPA_ALARM.
- Kurtosis above 1.2 cannot come from smooth modulation and needs impacts. Race classes still
  win whenever their lines beat the chance level ZC = 3.57.
- No new weights. Fault orders still come only from `t2w_base.fault_orders()`.

## Result on these cases (eval2.py)
| # | true | iter2 | logits N/IR/B/OR | kappa_max |
|---|---|---|---|---|
| 0 | B | B | 3.00 / 1.04 / 3.57 / 3.35 | 6.41 |
| 1 | B | B | 3.00 / 1.41 / 3.57 / 3.20 | 9.72 |
| 2 | B | **B** | 3.00 / 1.00 / 3.57 / 1.87 | 2.40 |
| 3-7 | Normal | Normal | B 0.85-1.84 | 0.34-0.74 |

- 8/8 correct, balanced accuracy 1.00 (iter1: 0.83).
- Margins on kappa: healthy windows reach at most 0.74, against an alarm at 1.20. #2 sits at
  2.40, twice the alarm.

## Risks
- **False alarms on other machines.** A machine whose healthy vibration has stronger shaft
  modulation (m > 0.5) or real non-bearing impacts (gear mesh, looseness, electrical spikes)
  would now raise B. The healthy margin dropped from about 3.4x (iter1) to about 1.6x.
- **IR/OR faults turning into B.** An IR or OR fault whose race lines score below ZC but whose
  signal is impulsive is now called B more readily than in iter1. Before, v1 would have called
  it Normal, or a race class if its score was between TAU and ZC.
- **Thin margin on #0.** It is unchanged: B 3.57 against OR 3.35.
- **Possible next step.** Require a race verdict to be backed by a harmonic series, and cap the
  impulsiveness evidence by checking that kappa is not explained by a single burst.
