"""Exp. 08: redes congeladas del exp. 06 evaluadas en máquinas nuevas (ver PROTOCOL.md)."""
import os, sys, io, zipfile, numpy as np
from scipy.signal import resample_poly
HERE = os.path.dirname(os.path.abspath(__file__))
E6 = os.path.join(HERE, "..", "06_automated_loop")
sys.path[:0] = [E6]
import eval_06 as E                                                   # noqa: E402
from targets import pack, windows, DATA                               # noqa: E402
QUICK = os.environ.get("T2W_QUICK") == "1"
SUT_GEOM = (9, 0.375, 46.0 / 25.4)
INFO = {}


def sutstel():
    zf = zipfile.ZipFile(os.path.join(DATA, "SUTSTEL", "sut.zip"))
    code = {"N": 0, "IR": 1, "B": 2, "OR": 3}
    X, y, rpm, cond, extra = [], [], [], [], []
    for name in sorted(zf.namelist()):
        p = name.split("/")
        if not name.endswith(".csv") or p[1] not in code or (QUICK and p[3] != "TQ00"):
            continue
        v = np.loadtxt(io.TextIOWrapper(zf.open(name)), delimiter=",", skiprows=1, usecols=1)
        s = resample_poly(v - v.mean(), 15, 8)                         # 25,6 -> 48 kHz
        r = int(p[4][1:])
        for w in windows(s):
            X.append(w); y.append(code[p[1]]); rpm.append(r); cond.append(f"{p[2]}_{p[3]}_{p[4]}"); extra.append(f"{p[2]}|{p[3]}")
    T = pack(X, y, rpm, cond, extra, SUT_GEOM)
    te = ~T["base"]; INFO["rpm"] = T["rpm"][te]; INFO["pos"] = np.array([e.split("|")[0] for e in T["extra"][te]])
    return T


_metrics = E.metrics
def metrics(y, p):                                                     # añade desgloses descriptivos
    m = _metrics(y, p)
    if "rpm" in INFO and len(y) == len(INFO["rpm"]):
        m["by_speed"] = {int(r): _metrics(y[INFO["rpm"] == r], p[INFO["rpm"] == r])["balanced_acc"] for r in np.unique(INFO["rpm"])}
        m["by_position"] = {s: _metrics(y[INFO["pos"] == s], p[INFO["pos"] == s])["balanced_acc"] for s in np.unique(INFO["pos"])}
    return m


if __name__ == "__main__":
    E.metrics = metrics
    E.TARGETS = {"T5_sutstel": sutstel}
    E.HERE = HERE                                                      # resultados en esta carpeta, no en la del exp. 06
    if QUICK:
        E.DRAWS = [1]
    E.main()
    if QUICK:
        os.replace(os.path.join(HERE, "results.json"), os.path.join(HERE, "results_quick.json"))
