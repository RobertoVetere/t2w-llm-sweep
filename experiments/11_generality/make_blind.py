"""Genera v1 ciega a una clase (IR u OR): se borra su plantilla del código y su logit queda constante (nunca gana).
Salida: blind_IR.py y blind_OR.py, autocontenidos, con la misma interfaz que handnet.py (HandNet, fault_orders, ...)."""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "..", "01_cwru_zero_data", "handnet.py")).read()
NAME = {"IR": "inner-race", "OR": "outer-race"}


def make(c):
    s = SRC
    keep = [k for k in ("IR", "B", "OR") if k != c]
    s = s.replace('"""Red escrita a mano', f'"""[Deployed version WITHOUT a {NAME[c]} ({c}) detector: the {c} template was removed and the {c}\nlogit is a constant that never wins.]\n\nRed escrita a mano', 1)
    # plantillas: se borra la línea de la clase
    s = re.sub(rf'\n        "{c}":\s*\[[^\n]*\],', '', s)
    s = s.replace('for c in ["IR", "B", "OR"]:', f'for c in {keep!r}:   # sin plantilla {c}')
    s = s.replace("        H = np.zeros((3, len(slots)))\n        s = 0\n        for c, hw in enumerate(harm_w):",
                  f"        H = np.zeros((3, len(slots)))\n        s = 0\n        for c, hw in zip({[['IR','B','OR'].index(k) for k in keep]!r}, harm_w):")
    s = s.replace("        for c in range(3):\n            Wh[c + 1, c] = 1.0",
                  f"        for c in range(3):\n            Wh[c + 1, c] = 1.0\n        Wh[{['IR','B','OR'].index(c) + 1}, :] = 0.0; bh[{['IR','B','OR'].index(c) + 1}] = -10.0   # {c}: sin detector, logit constante")
    assert s.count("sin detector") == 1 and s.count(f'"{c}":') == 0, c
    open(os.path.join(HERE, f"blind_{c}.py"), "w").write(s)


if __name__ == "__main__":
    for c in ("IR", "OR"):
        make(c)
    print("ok")
