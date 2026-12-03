You are iteration {ITER} of an automated research loop. Work ONLY inside this directory: {SANDBOX}
Do not read, list or search anything outside it, and do not use the internet.

## Situation
A small PyTorch network (`t2w_base.py`, class `Net(machine)`) monitors a three-phase induction motor through its stator
currents. Input: (B, C, N) sampled at 3200 Hz, C = 3 (phases A, B, C) or C = 1 (phase A only), N between 3200 and 12800
(1 to 4 s); `machine` = dict with `P` (pole pairs) and `rated_slip`. It outputs 4 logits in the order Healthy, BRB (broken
rotor bar), VU (voltage unbalance), SE (static eccentricity). All its weights were written from physics, with no data.
It has no broken-rotor-bar detector: its BRB logit is a constant that never wins (see the note at the top of
`t2w_base.py`).

{CASES_TEXT}
Read the failure reports in this directory (`report_v1.md`, and `report_iter*.md` / `REASONING_iter*.md` if present).

## Your task
Improve the network by reasoning, and write the result as `iter{ITER}.py` with:
- a class `Net(torch.nn.Module)` with the same constructor and `forward` as `t2w_base.Net`, returning logits (B, 4) in the
  same order;
- every frequency derived from the current itself and from `machine`, never hard-coded, because the network will be moved,
  unchanged except for `machine`, to motors of other makers, sizes and supply frequencies; some of them give phase A only,
  so the broken-bar detector must work from phase A alone; the amplitude unit differs between motors;
- every weight or threshold set from a formula or from a physical argument written in a comment next to it.
Also write `REASONING_iter{ITER}.md`: what you observed, what you changed and why, and which of these cases you
expect to get right.
{STOP_CLAUSE}

## Rules (a script rejects your file if they are broken)
Forbidden: gradient descent, optimizers, least squares or any regression fit, automated search that scores candidate
parameters on these cases, and copying cases or statistics of cases into the weights at construction time.
Your `iter{ITER}.py` must not contain: `backward(`, `torch.optim`, `.fit(`, `lstsq`, `linalg.solve`, `minimize`,
`curve_fit`, `sklearn`, `autograd`, `requires_grad=True`, `polyfit`, `np.load`, `torch.load`, `open(`, `cases.npz`, `pickle`.
Allowed: analysing these signals with any tool you write (in separate scripts), running your network on them, and
choosing a small number of thresholds by inspection with a stated physical justification.

The network must stay physically meaningful. When you finish, reply with a short summary (what changed, expected result
on these cases).
