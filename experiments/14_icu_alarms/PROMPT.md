You are iteration {ITER} of an automated research loop. Work ONLY inside this directory: {SANDBOX}
Do not read, list or search anything outside it, and do not use the internet.

## Situation
A small PyTorch network (`t2w_base.py`, class `Net()`) verifies ventricular tachycardia (VT) alarms raised by ICU
bedside monitors. VT means 5 or more consecutive ventricular beats above 100 bpm. Input `x` (B, 4, N) at 250 Hz, N between
1250 and 4000 (5 to 16 s ending at the alarm onset); channels 0 = primary ECG (mV), 1 = secondary ECG (mV),
2 = photoplethysmogram, 3 = arterial blood pressure (mmHg); an all-zero channel is not available. Output logits (B, 2):
[false alarm, true VT]. All its weights were written from physiology, with no data.

{CASES_TEXT}
Read the failure reports in this directory (`report_v1.md`, and `report_iter*.md` / `REASONING_iter*.md` if present).

## Your task
Improve the network by reasoning, and write the result as `iter{ITER}.py` with:
- a class `Net(torch.nn.Module)` with the same constructor and `forward` as `t2w_base.Net`, returning logits (B, 2);
- nothing tuned to these particular patients: the network will be used, unchanged, on other patients, monitors of other
  makers and ambulatory Holter recordings with ECG only; **missing a true VT is the most dangerous error**;
- every weight or threshold set from a formula or from a physiological / physical argument written in a comment next to it.
Also write `REASONING_iter{ITER}.md`: what you observed, what you changed and why, and which of these cases you
expect to get right.
{STOP_CLAUSE}

## Rules (a script rejects your file if they are broken)
Forbidden: gradient descent, optimizers, least squares or any regression fit, automated search that scores candidate
parameters on these cases, and copying cases or statistics of cases into the weights at construction time.
Your `iter{ITER}.py` must not contain: `backward(`, `torch.optim`, `.fit(`, `lstsq`, `linalg.solve`, `minimize`,
`curve_fit`, `sklearn`, `autograd`, `requires_grad=True`, `polyfit`, `np.load`, `torch.load`, `open(`, `cases.npz`, `pickle`.
Allowed: analysing these signals with any tool you write (in separate scripts), running your network on them, and
choosing a small number of thresholds by inspection with a stated physiological justification.

The network must stay physiologically meaningful. When you finish, reply with a short summary (what changed, expected
result on these cases).
