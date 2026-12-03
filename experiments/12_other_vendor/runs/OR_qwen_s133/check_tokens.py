src = ""
with open("iter1.py", "rb") as fh:   # analysis-side check only
    src = fh.read().decode()
bad = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve", "minimize",
       "curve_fit", "sklearn", "autograd", "requires_grad=True", "polyfit",
       "np.load", "torch.load", "open(", "cases.npz", "pickle"]
hits = [t for t in bad if t in src]
print("forbidden hits in iter1.py:", hits if hits else "NONE")
import iter1, inspect
print("Net signature:", inspect.signature(iter1.Net.__init__))
print("fault_orders imported from t2w_base:", "fault_orders" in src and "from t2w_base import" in src)
# no hard-coded Hz fault frequencies: all orders come from fault_orders()
import ast
tree = ast.parse(src)
print("parses OK; classes:", [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)])
