You are iteration {ITER} of an automated research loop. Work ONLY inside this directory: {SANDBOX}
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

{CASES_TEXT}
Read the failure reports in this directory (`report_v1.md`, and `report_iter*.md` / `REASONING_iter*.md` if present).

## Your task
Improve the network by reasoning, and write the result as `iter{ITER}.py` with:
- a class `Net(torch.nn.Module)` whose constructor is `Net(rpm)` and whose `forward(x)` takes `x` of shape (B, 1, 192000)
  and returns logits (B, 4) in the order Normal, IR, B, OR;
- every fault frequency taken from `t2w_base.fault_orders()` (import from `t2w_base`), never hard-coded, so that the
  bearing geometry can be changed later; the network will be moved, unchanged except for geometry and speed, to other
  axleboxes and bearings (ball, cylindrical or spherical roller) running from about 200 to 2000 rpm;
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
