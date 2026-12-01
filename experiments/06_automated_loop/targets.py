"""Cargadores de las máquinas de destino del exp. 06 (ver PROTOCOL.md).

Cada cargador devuelve un dict con:
  X (n, 24000) float32 a 48 kHz, y (n,) en {0: sana, 1: IR, 2: bola, 3: OR}, rpm (n,), cond (n,) condición
  (carga/velocidad), base (n,) bool = ventanas de línea base sana (no se evalúan), geom (nb, dball_in, dpitch_in) o None
  (= geometría de CWRU), extra (n,) etiqueta libre para desgloses.
Escritos viendo solo la estructura de los ficheros (nombres, cabeceras, metadatos), antes de ejecutar evaluate.py.
"""
import os, re, io, glob, zipfile, numpy as np
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("T2W_DATA", os.path.join(HERE, "..", "..", "data"))
WIN = 24000


def windows(sig, max_s=20.0, fs=48000):
    sig = sig[: int(max_s * fs)]
    n = len(sig) // WIN
    return [sig[i * WIN:(i + 1) * WIN].astype(np.float32) for i in range(n)]


def mark_baseline(y, cond):
    """Primer 25 % de las ventanas sanas de cada condición = línea base (no se evalúa)."""
    base = np.zeros(len(y), bool)
    for c in np.unique(cond):
        h = np.where((cond == c) & (y == 0))[0]
        base[h[: len(h) // 4]] = True
    return base


def in_range(geom, rpms):
    """Desviación (ver PROTOCOL.md): velocidades en las que todas las frecuencias de las plantillas de v1 caen dentro de la
    rejilla de envolvente de la red (5-600 Hz). Fuera de ella la red no puede representar la línea y no se construye."""
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "01_cwru_zero_data"))
    import handnet
    old = (handnet.NB, handnet.DBALL, handnet.DPITCH)
    if geom: handnet.NB, handnet.DBALL, handnet.DPITCH = geom
    ok = {}
    for r in np.unique(rpms):
        f = [m * r / 60.0 for c in ("IR", "B", "OR") for m, _ in handnet.templates()[c]]
        ok[int(r)] = min(f) >= handnet.FGRID[0] and max(f) <= handnet.FGRID[-1]
    handnet.NB, handnet.DBALL, handnet.DPITCH = old
    return ok


def pack(X, y, rpm, cond, extra, geom):
    keep = in_range(geom, rpm); m = np.array([keep[int(r)] for r in rpm])
    X = [x for x, k in zip(X, m) if k]; y, rpm, cond, extra = (np.array(a)[m] for a in (y, rpm, cond, extra))
    y, cond = np.array(y), np.array(cond)
    return dict(X=np.stack(X), y=y, rpm=np.array(rpm), cond=cond, base=mark_baseline(y, cond),
                extra=np.array(extra), geom=geom)


# ---------- T1: CWRU prueba 2 (limpia del exp. 04) ----------
def cwru_test2():
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "04_online_weight_learning"))
    from test2 import load_test2
    X, y, rpm, size = load_test2()[:4]
    return dict(X=X, y=y, rpm=rpm, cond=np.array([str(r) for r in rpm]), base=np.zeros(len(y), bool),
                extra=np.array(size), geom=None)


# ---------- T2: HAUST-LDV (reglas del exp. 05) ----------
def haust():
    X, y, rpm, cond, extra = [], [], [], [], []
    code = {"H": 0, "I": 1, "R": 2, "O": 3}
    for f in sorted(glob.glob(os.path.join(DATA, "HAUST-LDV", "*.csv"))):
        ld, st = os.path.basename(f)[:-4].split("-")
        v = np.loadtxt(f, delimiter=";", skiprows=1, usecols=1); v = v - v.mean()
        acc = np.diff(v, prepend=v[0]) * 48000.0                       # velocidad -> aceleración
        n = len(acc) // WIN
        for i in range(n):                                            # registro completo, como en el exp. 05
            X.append(acc[i * WIN:(i + 1) * WIN].astype(np.float32)); y.append(code[st[0]]); rpm.append(1804)
            cond.append(ld); extra.append(st)
    return pack(X, y, rpm, cond, extra, (9, 0.375, 46.0 / 25.4))


# ---------- T3: HS Aalen, SKF 6314 ----------
def aalen():
    """51,2 kHz; cada CSV = 1 s con una columna 'Acceleration [g]'; ficheros 001-020 = primeros 20 s.
    Sin documentación de geometría en el conjunto -> nominal SKF 6314 (protocolo): 8 bolas de 25,4 mm, d_m = 110 mm."""
    zf = zipfile.ZipFile(os.path.join(DATA, "AALEN", "6314_51k.zip"))
    code = {"Healthy": 0, "IR": 1, "OR": 3}
    X, y, rpm, cond, extra = [], [], [], [], []
    for name in sorted(zf.namelist()):
        m = re.match(r"51,2kHz/(\d+Nm)_(\d+)RPM/(\w+)/(\d{3})_", name)
        if not m or m.group(3) not in code or int(m.group(4)) > 20:
            continue
        v = np.loadtxt(io.TextIOWrapper(zf.open(name)), skiprows=1); v = v - v.mean()
        s = resample_poly(v, 15, 16)                                  # 51,2 -> 48 kHz
        for w in windows(s):
            X.append(w); y.append(code[m.group(3)]); rpm.append(int(m.group(2)))
            cond.append(f"{m.group(1)}_{m.group(2)}"); extra.append(m.group(3))
    return pack(X, y, rpm, cond, extra, (8, 1.0, 110.0 / 25.4))


# ---------- T4: WUST, rodamientos de rodillos cilíndricos ----------
def wust():
    """README del conjunto: HRB N205EM (sana, OR, rodillo) y NU205EM (IR), mismas dimensiones principales, 13 rodillos,
    sin diámetro de rodillo ni primitivo -> catálogo publicado del N205EM: rodillo 6 mm, d_m = 40 mm
    (Journal of Northeastern University 46(11):73-81, 2025, tabla 1). 20 kHz, ASCII de una columna, 50 s.
    Protocolo: solo la repetición 1, sin fallo compuesto (ORB), primeros 20 s."""
    import csv
    cache = os.path.join(DATA, "CRB", "wust_trial1_20s.npz")
    if not os.path.exists(cache):
        zf = zipfile.ZipFile(os.path.join(DATA, "CRB", "data.zip")); root = "The WUST Cylindrical Roller Bearing Vibration Dataset/"
        meta = list(csv.DictReader(io.TextIOWrapper(zf.open(root + "metadata.csv"), encoding="utf-8-sig")))
        code = {"N": 0, "IR": 1, "B": 2, "OR": 3}
        X, y, rpm, cond, extra = [], [], [], [], []
        for m in meta:
            if m["fault_type"] not in code or m["trial"] != "1":
                continue
            raw = zf.open(root + m["relative_file_path"]).read(20 * 20000 * 24)
            v = np.array(raw.split()[: 20 * 20000], dtype=np.float64); v = v - v.mean()
            s = resample_poly(v, 12, 5)                                # 20 -> 48 kHz
            for w in windows(s):
                X.append(w); y.append(code[m["fault_type"]]); rpm.append(int(m["speed_rpm"]))
                cond.append(f'{m["load"]}_{m["speed_rpm"]}')
                extra.append(f'{m["fault_type"]}|{m["orientation_deg"]}|{m["width_mm"]}|{m["speed_rpm"]}')
        np.savez(cache, X=np.stack(X), y=np.array(y), rpm=np.array(rpm), cond=np.array(cond), extra=np.array(extra))
    d = np.load(cache)
    return pack(list(d["X"]), d["y"], d["rpm"], d["cond"], d["extra"], (13, 6.0 / 25.4, 40.0 / 25.4))


TARGETS = {"T1_cwru_test2": cwru_test2, "T2_haust": haust, "T3_aalen_6314": aalen, "T4_wust_roller": wust}
