"""Final acceptance check for the iteration-2 deliverable (separate script)."""
import inspect
import numpy as np
import torch
import t2w_base as T
import iter2

# interface contract
assert issubclass(iter2.Net, torch.nn.Module), "Net must be an nn.Module"
sig = inspect.signature(iter2.Net.__init__)
assert list(sig.parameters)[1] == "rpm", "constructor must be Net(rpm)"
net = iter2.Net(1730)
out = net(torch.randn(3, 1, T.WIN))
assert tuple(out.shape) == (3, 4), "forward (B,1,24000) -> (B,4)"
nparams = sum(1 for _ in net.parameters())
assert nparams > 0
assert all(not p.requires_grad for p in net.parameters()), "weights frozen"

# logits order probe: silent -> Normal; synthetic IR burst -> IR must win
o = T.fault_orders()
fr = 1730 / 60.0
t = np.arange(T.WIN) / T.FS
x = 0.3 * np.sin(2 * np.pi * fr * t) + 0.2 * np.sin(2 * np.pi * 2 * fr * t)
f0 = o['bpfi'] * fr
step = max(1, int(round(T.FS / f0)))
rng = np.random.default_rng(1)
tt = np.arange(96) / T.FS
b = 1.0 * np.exp(-tt / 0.002) * np.sin(2 * np.pi * 4200 * tt)
for i0 in range(0, T.WIN - 96, step):
    x[i0:i0 + 96] += b
x = x + 0.05 * rng.standard_normal(T.WIN)
lg = net(torch.tensor(np.stack([np.zeros(T.WIN), x, x]), dtype=torch.float32)
         .reshape(3, 1, T.WIN))
CLS = ["Normal", "IR", "B", "OR"]
print("silent:", " ".join(f"{v:.2f}" for v in lg[0].tolist()), "->", CLS[int(lg[0].argmax())])
print("IR burst:", " ".join(f"{v:.2f}" for v in lg[1].tolist()), "->", CLS[int(lg[1].argmax())])
assert int(lg[0].argmax()) == 0 and int(lg[1].argmax()) == 1

# fault orders come from t2w_base (no hard-coded fault frequencies)
import t2w_base
o2 = t2w_base.fault_orders()
src = inspect.getsource(iter2.templates)
assert "fault_orders" in src
assert not any(str(round(v, 3)) in src for v in o2.values()), "no hard-coded order values"

print("ALL ACCEPTANCE CHECKS PASSED")
