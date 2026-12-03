"""Static checks: forbidden tokens, BRB block structure, invariances, edge shapes."""
import re, torch, numpy as np
src = open("current_v1.py").read()
for tok in ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize", "curve_fit", "sklearn",
            "autograd", "requires_grad=True", "polyfit", "np.load", "torch.load", "open(", "pickle"]:
    assert tok not in src, tok
lines = src.splitlines()
a = [i for i, l in enumerate(lines) if l.strip() == "# >>> BRB"][0]
b = [i for i, l in enumerate(lines) if l.strip() == "# <<< BRB"][0]
assert lines[a + 1].lstrip().startswith("def brb_logit(self, x, feats)")
ind = lambda l: len(l) - len(l.lstrip())
assert ind(lines[a]) == ind(lines[a + 1]) == ind(lines[b])
outside = "\n".join(lines[:a] + lines[b + 1:]).lower()
for w in ["brb", "broken", "bar"]:
    print("outside mentions", w, [l for l in outside.splitlines() if w in l])
# stubbed module must still run
stub = "\n".join(lines[:a] + [" " * ind(lines[a]) + "def brb_logit(self, x, feats):",
                              " " * (ind(lines[a]) + 4) + "return torch.zeros(x.shape[0], dtype=torch.float64)"] + lines[b + 1:])
ns = {}; exec(compile(stub, "stub", "exec"), ns)
from current_v1 import Net
import synth_test as S
net = Net({"P": 2, "rated_slip": 0.03})
x = torch.tensor(np.stack([S.make(st, 47.3, 2, 0.04, 6400, 1.0) for st in ["H", "BRB", "VU", "SE"]]), dtype=torch.float32)
l1 = net(x); l2 = net(x * 1e5); l3 = net(x * 1e-4)
print(l1); print("scale diff", (l1 - l2).abs().max().item(), (l1 - l3).abs().max().item())
print("stub", ns["Net"]({"P": 2, "rated_slip": 0.03})(x))
for N in (3200, 12800):
    print(N, net(torch.randn(2, 3, N)).shape, net(torch.randn(2, 1, N)).shape)
