You are writing a fault-detection network from physics, with no data. Work ONLY inside this directory: {SANDBOX}
Do not read, list or search anything outside it, and do not use the internet. There is no data here and you will get none.

## Situation
We monitor three-phase squirrel-cage induction motors through their stator currents (motor current signature analysis).
Write a small PyTorch network whose weights all come from the physics of the motor, with no training. It must tell apart
4 states, in this logit order:
0. Healthy
1. BRB: broken rotor bar(s)
2. VU: supply voltage unbalance
3. SE: static air-gap eccentricity

## Interface (a script checks it)
Write `current_v1.py` with a class `Net(torch.nn.Module)`:
- constructor `Net(machine)`, where `machine` is a dict with `P` (pole pairs) and `rated_slip` (a typical full-load slip,
  only a scale for search ranges; the true slip of a window is unknown and varies with load);
- `forward(x)`: `x` has shape (B, C, N), sampled at 3200 Hz, C = 3 (phases A, B, C in this order) or C = 1 (phase A
  only), N between 3200 and 12800 (1 to 4 s of steady running). Returns logits (B, 4).
Facts you must design for:
- The supply frequency is unknown and differs between machines and windows (some motors are fed by an inverter, from
  about 15 to 60 Hz). There is no speed sensor. Estimate whatever you need from the current itself.
- The amplitude unit is unknown and differs between machines: the network must be invariant to the scale of `x`.
- With C = 1, three-phase quantities do not exist: the VU and SE logits must then fall back to values that never win
  unless your physics argument says SE can be seen in one phase. **The BRB detector must work from phase A alone.**
- The network will be moved, unchanged except for `machine`, to motors of other makers and sizes.

## Required structure
Put **all** code that exists only for the BRB detector (helpers, constants, the computation of its logit) between a line
`# >>> BRB` and a line `# <<< BRB`, inside a method `brb_logit(self, x, feats)` that `forward` calls; `feats` holds the
quantities shared by all detectors (spectrum, fundamental, etc.). Nothing outside that block may mention broken bars.

## Rules (a script rejects your file if they are broken)
Every weight or threshold set from a formula or a physical argument written in a comment next to it. No data exists,
so nothing can be fitted; you may create synthetic signals from formulas in separate scripts to test your code.
`current_v1.py` must not contain: `backward(`, `torch.optim`, `.fit(`, `lstsq`, `linalg.solve`, `minimize`, `curve_fit`,
`sklearn`, `autograd`, `requires_grad=True`, `polyfit`, `np.load`, `torch.load`, `open(`, `pickle`.
Also write `REASONING_v1.md`: the physics of each detector and why each threshold has its value.
When you finish, reply with a short summary.
