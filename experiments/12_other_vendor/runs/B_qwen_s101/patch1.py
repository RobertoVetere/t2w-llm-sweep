src = "analyze1.py"
t = open(src).read()
t = t.replace("X[i][:, None]", "X[i][None, :]")
open(src, "w").write(t)
print("patched")
