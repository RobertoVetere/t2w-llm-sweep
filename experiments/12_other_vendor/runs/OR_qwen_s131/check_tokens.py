import re, sys

with open("iter1.py") as fh:
    text = fh.read()
bad = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize",
       "curve_fit", "sklearn", "autograd", "requires_grad=True", "polyfit",
       "np.load", "torch.load", "open(", "cases.npz", "pickle"]
found = [t for t in bad if t in text]
print("forbidden tokens found:", found if found else "NONE")
print("imports fault_orders from t2w_base:",
      "from t2w_base import" in text and "fault_orders" in text)
print("class Net defined:", re.search(r"^class Net\(torch.nn.Module\)", text, re.M) is not None)
print("constructor takes rpm:", re.search(r"def __init__\(self, rpm\)", text) is not None)
print("forward takes x:", re.search(r"def forward\(self, x", text) is not None)
sys.exit(1 if found else 0)
