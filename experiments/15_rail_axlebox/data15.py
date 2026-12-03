"""Exp. 15: cargadores (ver PROTOCOL.md). Ventanas de 4 s a 48 kHz (192 000 muestras).
citef(): UPM-CITEF, Rod_1, los tres estudios. Clases: 0 sano, 1 IR, 2 rodillo (B), 3 OR, 4 OR + rodillos.
Caché en data/cache15_citef.npz."""
import os, glob, re, math, numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "..", "data")
WIN = 192000; CODE = {"IR": 1, "RE": 2, "OR": 3, "ORRE": 4}
GEOM_CITEF = (15, 0.17944, 1.0, math.radians(12.3))


def citef():
    cache = os.path.join(DATA, "cache15_citef.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False); return {k: z[k] for k in z.files}
    X, cls, rpm, study, comp, level, rep, t0, fname = [], [], [], [], [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(DATA, "UPMCITEF", "*", "*.mat"))):
        m = re.match(r"\d+_(\d+)_S1_([A-Z]+)_F(\d)_R(\d)", os.path.basename(f))
        x = loadmat(f)["Rod_1"].ravel().astype(np.float64); x = resample_poly(x - x.mean(), 6, 5).astype(np.float32)
        lev = int(m.group(3)); c = 0 if lev == 0 else CODE[m.group(2)]
        for i in range(len(x) // WIN):
            X.append(x[i * WIN:(i + 1) * WIN]); cls.append(c); rpm.append(int(m.group(1)))
            study.append(os.path.basename(os.path.dirname(f))); comp.append(m.group(2)); level.append(lev)
            rep.append(int(m.group(4))); t0.append(4 * i); fname.append(os.path.basename(f))
    out = dict(X=np.stack(X)[:, None], y=np.array(cls), rpm=np.array(rpm), study=np.array(study), comp=np.array(comp),
               level=np.array(level), rep=np.array(rep), t0=np.array(t0), fname=np.array(fname))
    np.savez(cache, **out); return out


def pool_mask(d):
    """Reserva de casos: estudio 2023 (Zenodo 8241764), primeros 20 s."""
    return (d["study"] == "8241764") & (d["t0"] + 4 <= 20)


def t1_mask(d):
    return ((d["study"] == "8241764") & (d["t0"] >= 24)) | (d["study"] != "8241764")
