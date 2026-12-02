# REASONING iter1

## What I observed (analysis scripts: `analysis_zs.py`, `analysis_imp.py`, `analysis_tools.py`, `analysis_check.py`, `analysis_eval.py`)

- **No BSF lines in the ball windows.** The z-scores of the envelope spectrum at BSF, 2xBSF and 4xBSF are at most about 2. v1's ball template has nothing to grab.
- **Windows 0 and 1 (21 and 14 mil)** have a weak, smeared line near BPFO (z about 3.5). This is why v1 called them OR, with OR logits 3.35 and 3.14, only just above TAU=3.
- **Windows 0 and 1 are very impulsive.** Kurtosis of the band-passed signal:

  | | 1-3 kHz | 3-6 kHz |
  |---|---|---|
  | Window 0 | 9.4 | 8.0 |
  | Window 1 | 12.2 | 10.2 |
  | Healthy windows | 2.8-3.5 | 2.8-3.5 |

- **Window 2 (7 mil)** has kurtosis close to Gaussian in 1-6 kHz (3.5). Its only impulsive band is 10-16 kHz, at kurtosis 5.9 against 3.4-3.6 for the healthy windows. Its broadband RMS is also 2-4 times higher. I did not use that, because absolute energy does not carry over to other machines.
- **What this means physically:** a ball defect hits the races intermittently and irregularly, because the ball's spin axis wanders. The signal becomes impulsive, but the impacts are not periodic at any line in the template. Race defects sit at a fixed place, so their impacts are strictly periodic (BPFO or BPFI, 1-2 % slip) and they give strong lines.
- **Tried and rejected: cage modulation.** I tested an indicator from the envelope lines at FTF, 2FTF and 3FTF. A Monte Carlo run on synthetic white Gaussian noise puts its 99.9 % null level, taking the max over bands, at about 2.4. The ball windows only reach 1.6-1.9, so the indicator cannot be justified. It also carries a false-alarm risk from belt frequencies near 0.4x on other machines.

## What I changed

Normal, IR and OR logits are identical to v1. Only the B logit changes:

```
B = max(v1_ball_score, ball_imp)
ball_imp = TAU + BETA*min(k - K_THR, K_SAT) - GAMMA*relu(max(score_IR, score_OR) - TAU)
```

where `k` is the excess kurtosis of each band-passed signal (the v1 filter bank), taking the max over bands.

| Constant | Value | Physical argument |
|---|---|---|
| K_THR | 1 | Healthy background is Gaussian (kurtosis 3); the classical rule "kurtosis > 4" signals repetitive impacting |
| BETA | 0.25 | Maps the impulsive range of excess kurtosis (about 5-10) onto a few z-units, so impulsiveness alone only beats a weak race line |
| GAMMA | 1 | "Explaining away": each z-unit of race-line evidence above the alarm level cancels one z-unit of ball evidence (same units) |
| K_SAT | 2/BETA = 8 | Beyond moderate values, kurtosis encodes how clean or isolated the impacts are, not where the defect is. A clean IR train reaches excess kurtosis 20+. With the cap and GAMMA=1, any race line with z > TAU+1 = 4 always beats ball_imp, so v1's IR/OR decisions with a clear line are untouched |

All fault frequencies still come from `fault_orders()` through `HandNet`. No case data or case statistics are in the weights.

## Checks on synthetic signals only (`analysis_check.py`)

- **White Gaussian noise (200 windows at 1730 and 1797 rpm):** iter1 and v1 give identical predictions (199 Normal, 1 OR).
- **Periodic OR and IR impact trains:** I varied SNR (0.1-6), jitter (1-3 %), resonance (1.5-5 kHz) and rpm (1730, 1797). The predictions are identical to v1 except for 1 of 30 at the extreme setting (SNR 0.1, 3 % jitter, IR), which flipped to B.
- **Irregular ball-like impacts** (2xBSF with dropouts, 5-20 % jitter, FTF amplitude modulation): v1 calls them Normal (or B in 16 of 20 for the mildest case). iter1 calls all of them B.

## Expected result on these cases

| # | true | v1 | iter1 | logits N/IR/B/OR |
|---|---|---|---|---|
| 0 | B 21 | OR | **B** | 3.00 / 1.04 / 4.00 / 3.35 |
| 1 | B 14 | OR | **B** | 3.00 / 0.24 / 4.86 / 3.14 |
| 2 | B 7 | Normal | **B** | 3.00 / 0.59 / 3.48 / 2.21 |
| 3-7 | Normal | Normal | Normal | B logit 2.86-2.89 (healthy kurtosis ~3.5) |

I expect all 8 to be correct.

**Risks:**
- Window 2 depends only on the 10-16 kHz band (kurtosis 5.9 against the threshold of 4). Its B logit is only 0.48 above Normal, so the margin is thin.
- Healthy machines whose background kurtosis is above 4 would now raise a false B alarm.
- A genuine IR or OR fault with high kurtosis but only a marginal line (3 < z < 4) would now be called B.
