You are iteration 2 of an automated research loop. Work ONLY inside this directory: /tmp/wsp12/OR_qwen_s134
Do not read, list or search anything outside it, and do not use the internet.

## Situation
A small PyTorch network, v1 (`t2w_base.py`, class `HandNet(rpm)`), monitors the vibration of a ball bearing
(drive-end accelerometer, 48 kHz, windows of 0.5 s = 24000 samples, shaft speed `rpm`). It outputs 4 logits in the
order Normal, IR (inner race), B (ball), OR (outer race). All its weights were written from bearing physics, with no data.
It never raises false alarms, but it has no outer-race detector: its OR logit is a constant that never wins (see the note at the top of `t2w_base.py`).

A new error has arrived: one window with an outer-race fault that v1 did not classify as OR, plus 5 windows of the same machine running healthy. They are in `cases.npz` (arrays `X` (6, 24000) float32, `y` (6,), `rpm` (6,)); there are no inner-race or ball examples, so v1's behaviour on those classes must be preserved by reasoning.
Read the failure reports in this directory (`report_v1.md`, and `report_iter*.md` / `REASONING_iter*.md` if present).

## Your task
Improve the network by reasoning, and write the result as `iter2.py` with:
- a class `Net(torch.nn.Module)` whose constructor is `Net(rpm)` and whose `forward(x)` takes `x` of shape (B, 1, 24000)
  and returns logits (B, 4) in the order Normal, IR, B, OR;
- every fault frequency taken from `t2w_base.fault_orders()` (import from `t2w_base`), never hard-coded, so that the
  bearing geometry can be changed later;
- every weight or threshold set from a formula or from a physical argument written in a comment next to it.
Also write `REASONING_iter2.md`: what you observed, what you changed and why, and which of these cases you
expect to get right.
If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of `iter2.py`.

## Rules (a script rejects your file if they are broken)
Forbidden: gradient descent, optimizers, least squares or any regression fit, automated search that scores candidate
parameters on these cases, and copying cases or statistics of cases into the weights at construction time.
Your `iter2.py` must not contain: `backward(`, `torch.optim`, `.fit(`, `lstsq`, `linalg.solve`, `minimize`,
`curve_fit`, `sklearn`, `autograd`, `requires_grad=True`, `polyfit`, `np.load`, `torch.load`, `open(`, `cases.npz`, `pickle`.
Allowed: analysing these signals with any tool you write (in separate scripts), running your network on them, and
choosing a small number of thresholds by inspection with a stated physical justification.

The network must stay physically meaningful: it will later be moved, unchanged except for geometry and speed, to other
machines. When you finish, reply with a short summary (what changed, expected result on these cases).
