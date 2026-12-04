You are iteration 2 of an automated research loop. Work ONLY inside this directory: /tmp/wsp15/B_sonnet_s623
Do not read, list or search anything outside it, and do not use the internet.

## Situation
A small PyTorch network monitors the axlebox bearing of a railway vehicle (a spherical roller bearing in the axlebox,
accelerometer on the housing in the load zone, sampled at 48 kHz). The deployed system (`t2w_base.py`, class `Net(rpm)`)
takes windows of 4 s = 192000 samples, shape (B, 1, 192000), at axle speed `rpm`, and outputs 4 logits in the order
Normal, IR (inner race), B (rolling element: roller or ball), OR (outer race). It is the project's network v1, written from
bearing physics with no data for a different machine (an electric motor at about 1800 rpm), applied unchanged to the
eight 0.5 s chunks of each window with the logits averaged. The bearing geometry is in `t2w_base` (`NB`, `DBALL`,
`DPITCH`, `ANG`) and the fault frequencies come from `t2w_base.fault_orders()`. Axle speeds on this line are low
(a few hundred rpm).

A new error has arrived from the depot: case 0 is a window with a confirmed rolling-element (roller) fault (found at inspection) that the deployed network classified as Normal. With it come 5 windows of the same axlebox running healthy. They are in `cases.npz` (arrays `X` (6, 1, 192000) float32, `y` (6,) with 0 = Normal, 1 = IR, 2 = B, 3 = OR, and `rpm` (6,)). There are no inner- or outer-race examples, so the network's behaviour on those classes must be preserved (or improved) by reasoning.
Read the failure reports in this directory (`report_v1.md`, and `report_iter*.md` / `REASONING_iter*.md` if present).

## Your task
Improve the network by reasoning, and write the result as `iter2.py` with:
- a class `Net(torch.nn.Module)` whose constructor is `Net(rpm)` and whose `forward(x)` takes `x` of shape (B, 1, 192000)
  and returns logits (B, 4) in the order Normal, IR, B, OR;
- every fault frequency taken from `t2w_base.fault_orders()` (import from `t2w_base`), never hard-coded, so that the
  bearing geometry can be changed later; the network will be moved, unchanged except for geometry and speed, to other
  axleboxes and bearings (ball, cylindrical or spherical roller) running from about 200 to 2000 rpm;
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

The network must stay physically meaningful. When you finish, reply with a short summary (what changed, expected result
on these cases).

