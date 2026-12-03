t = open("analyze1.py").read()
t = t.replace("X[i][None, :]", "X[i][None, None, :]")
open("analyze1.py", "w").write(t)
print("patched2")
