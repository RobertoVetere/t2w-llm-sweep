"""Rule check for iter1.py (separate tool)."""
FORBIDDEN = ["backward(", "torch.optim", ".fit(", "lstsq", "linalg.solve",
             "minimize", "curve_fit", "sklearn", "autograd",
             "requires_grad=True", "polyfit", "np.load", "torch.load",
             "open(", "cases.npz", "pickle"]

with open("iter1.py") as f:
    src = f.read()

bad = [s for s in FORBIDDEN if s in src]
print("forbidden strings found:", bad if bad else "none")

# also confirm the required imports / structure are present
import ast
tree = ast.parse(src)
classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
print("classes defined:", classes)
imports = [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
           for a in n.names if a.asname is None]
print("from-imports:", imports)
assert "Net" in classes
assert "fault_orders" in imports and any("t2w_base" == m.module for m in ast.walk(tree)
                                         if isinstance(m, ast.ImportFrom))
print("OK" if not bad and "Net" in classes else "PROBLEM")
