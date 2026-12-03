"""Exp. 15, paso 0 (viabilidad, solo UPM-CITEF, máquina de desarrollo): la red de rodamientos v1 (exp. 01), cambiando solo
la geometría al FAG 22205E1KC3, en el banco de caja de grasa ferroviaria. ¿Qué avería se le escapa?
Geometría equivalente a los órdenes oficiales de Schaeffler (BPFO 6,1852; BPFI 8,8148; BSF 2,7015; FTF 0,4123):
NB = 15, d/D = 0,17944, ángulo de contacto 12,3 grados (reproduce los cuatro órdenes con error < 0,1 %).
Rod_1 (rodamiento con avería), 40 kHz -> 48 kHz, ventanas de 0,5 s; 20 ventanas repartidas por fichero.
  python feasibility15.py  -> feasibility15.json"""
import os, sys, glob, json, re, math, numpy as np, torch
from scipy.io import loadmat
from scipy.signal import resample_poly
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "..", "data", "UPMCITEF")
sys.path.insert(0, os.path.join(HERE, "..", "01_cwru_zero_data"))
import handnet as HN                                                   # noqa: E402
HN.NB, HN.DBALL, HN.DPITCH, HN.ANG = 15, 0.17944, 1.0, math.radians(12.3)
CODE = {"EE": 0, "IR": 1, "RE": 2, "OR": 3, "ORRE": 4}


def windows(path, n=20):
    m = loadmat(path); x = m["Rod_1"].ravel().astype(np.float64); x = resample_poly(x - x.mean(), 6, 5)
    starts = np.linspace(0, len(x) - 24000, n).astype(int)
    return np.stack([x[s:s + 24000] for s in starts]).astype(np.float32)


def main():
    o = HN.fault_orders(); print({k: round(v, 4) for k, v in o.items()})
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "*", "*.mat"))):
        m = re.match(r"\d+_(\d+)_S1_([A-Z]+)_F(\d)_R(\d)", os.path.basename(f)); rpm, comp, lev = int(m.group(1)), m.group(2), int(m.group(3))
        study = os.path.basename(os.path.dirname(f)); cls = 0 if lev == 0 else CODE[comp]
        X = windows(f); net = HN.HandNet(rpm).eval()
        with torch.no_grad(): L = net(torch.tensor(X)[:, None]).numpy()
        p = L.argmax(1)
        rows.append(dict(study=study, file=os.path.basename(f), rpm=rpm, comp=comp, level=lev, cls=cls, pred=np.bincount(p, minlength=4).tolist()))
        print(study, os.path.basename(f), "clase", cls, "pred", rows[-1]["pred"], flush=True)
    json.dump(rows, open(os.path.join(HERE, "feasibility15.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
