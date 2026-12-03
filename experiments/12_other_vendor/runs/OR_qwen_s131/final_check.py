import torch, numpy as np
from iter1 import Net

n = Net(1730)                       # int rpm, fresh process
x = torch.randn(2, 1, 24000)
with torch.no_grad():
    o = n(x)
print("fresh-process check OK, shape", tuple(o.shape))
print("n_params:", sum(p.numel() for p in n.parameters()))
print("requires_grad anywhere:", any(p.requires_grad for p in n.parameters()))
