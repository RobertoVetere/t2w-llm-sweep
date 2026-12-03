You are writing an alarm-verification network from physiology, with no data. Work ONLY inside this directory: {SANDBOX}
Do not read, list or search anything outside it, and do not use the internet. There is no data here and you will get none.

## Situation
ICU bedside monitors raise ventricular tachycardia (VT) alarms, and most of them are false (artifacts, noise, wide-QRS
rhythms, low-amplitude leads...). Write a small PyTorch network, with every weight written from physiology and signal
physics and no training, that looks at the signals just before an alarm and decides whether the VT alarm is true.
VT here means 5 or more consecutive ventricular beats at a rate above 100 beats per minute.

## Interface (a script checks it)
Write `icu_v1.py` with a class `Net(torch.nn.Module)`:
- constructor `Net()` with no arguments;
- `forward(x)`: `x` has shape (B, 4, N), sampled at 250 Hz, N between 1250 and 4000 (5 to 16 s ending at the alarm
  onset). Channels: 0 = primary ECG lead (mV), 1 = secondary ECG lead (mV), 2 = photoplethysmogram (arbitrary units),
  3 = arterial blood pressure (mmHg). **A channel that is all zeros is not available** (many alarms have no ABP, some no
  PLETH, some only one ECG lead). Gains and baselines differ between monitors and patients.
- returns logits (B, 2): [false alarm, true VT]. The VT is confirmed when the second logit is larger.
The network will be used on monitors and recorders of different makers, on patients it has never seen, including
ambulatory Holter recordings that have only ECG.

## Rules (a script rejects your file if they are broken)
Every weight or threshold set from a formula or a physiological / physical argument written in a comment next to it.
No data exists, so nothing can be fitted; you may create synthetic signals from formulas in separate scripts to test.
`icu_v1.py` must not contain: `backward(`, `torch.optim`, `.fit(`, `lstsq`, `linalg.solve`, `minimize`, `curve_fit`,
`sklearn`, `autograd`, `requires_grad=True`, `polyfit`, `np.load`, `torch.load`, `open(`, `pickle`.
Also write `REASONING_v1.md`: the physiology of each part and why each threshold has its value.
When you finish, reply with a short summary.
