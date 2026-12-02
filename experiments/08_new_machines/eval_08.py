"""Exp. 08: redes congeladas del exp. 06 evaluadas en máquinas nuevas (ver PROTOCOL.md)."""
import os, re, sys, io, zipfile, numpy as np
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


def mcc5():
    P = os.path.join(DATA, "MCC5", "MCC5-THU Motor", "MCC5-THU Motor_torque_circulation")
    code = {"health": 0, "bearing_inner": 1, "bearing_ball": 2, "bearing_outer": 3}
    X, y, rpm, cond, extra = [], [], [], [], []
    files = sorted(f for f in os.listdir(P) if f.endswith(".csv") and not f.startswith("._"))
    for f in files:
        m = re.match(r"(health|bearing_inner|bearing_ball|bearing_outer)(?:_([HL]))?_torque_circulation_(\d+)Nm_(\d+)rpm", f)
        if not m or m.group(4) not in ("1000", "2000") or (QUICK and m.group(3) != "20"):
            continue
        d = np.loadtxt(os.path.join(P, f), delimiter=",", usecols=(1, 5)); k, v = d[:, 0], d[:, 1] - d[:, 1].mean()
        thr = (k.max() + k.min()) / 2; up = np.where((k[1:] > thr) & (k[:-1] <= thr))[0]
        s = resample_poly(v, 15, 4).astype(np.float32)                 # 12,8 -> 48 kHz
        n = len(s) // 24000
        for i in range(n):
            a, b = i * 6400, (i + 1) * 6400                            # la misma ventana en muestras de 12,8 kHz
            e = up[(up >= a - 12800) & (up < b + 12800)]
            r = int(5 * round(60.0 * 12800 / np.median(np.diff(e)) / 5))
            X.append(s[i * 24000:(i + 1) * 24000]); y.append(code[m.group(1)]); rpm.append(r)
            cond.append(f"{m.group(3)}_{m.group(4)}"); extra.append(f"{m.group(4)}|{m.group(2) or '-'}")
    T = pack(X, y, rpm, cond, extra, (9, 0.3126, 1.537))
    te = ~T["base"]; INFO["rpm"] = np.array([int(e.split("|")[0]) for e in T["extra"][te]]); INFO["pos"] = np.array([e.split("|")[1] for e in T["extra"][te]])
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
    E.TARGETS = {"T5_sutstel": sutstel, "T6_mcc5_motor": mcc5}
    only = os.environ.get("T2W_TARGETS")
    if only:
        E.TARGETS = {k: v for k, v in E.TARGETS.items() if k in only.split(",")}
    E.HERE = HERE                                                      # resultados en esta carpeta, no en la del exp. 06
    if QUICK:
        E.DRAWS = [1]
    E.main()
    if QUICK:
        os.replace(os.path.join(HERE, "results.json"), os.path.join(HERE, "results_quick.json"))
    elif os.environ.get("T2W_TARGETS"):
        os.replace(os.path.join(HERE, "results.json"), os.path.join(HERE, "results_" + os.environ["T2W_TARGETS"] + ".json"))
