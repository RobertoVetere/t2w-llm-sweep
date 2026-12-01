"""Piloto exploratorio (NO es la prueba limpia): ¿se transfiere a otra máquina, sin casos nuevos,
lo aprendido con los 20 casos de CWRU?

Máquina de destino: VIT Vellore SpectraQuest (Zenodo 10.5281/zenodo.20483719, 1 jun 2026).
Rodamiento MB ER-10K según el registro: 8 bolas, bola 0,34 in, diámetro primitivo 1,49 in.
Archivos sin carga (0 g) a 1000/1500/2000 rpm, eje Z (acelerómetro montado en vertical),
12,8 kHz remuestreado a 48 kHz (ancho de banda 6,4 kHz), ventanas de 0,5 s.

Lo único que se cambia al pasar de máquina es la física: geometría del rodamiento y velocidad.
Ningún método ve etiquetas de la máquina nueva.
  - v1, iter3            : redes escritas por el LLM, solo con la geometría nueva.
  - iter3 + línea base   : además, el nivel de alarma se expresa respecto a la vibración de las
                           ventanas sanas de esa máquina (como haría un técnico con su línea base).
  - gradiente            : los mismos 3 métodos entrenados con los 20 casos de CWRU (5 semillas),
                           aplicados a la máquina nueva con la geometría nueva donde la usan.
"""
import os, sys, json, glob, numpy as np, torch, torch.nn as nn
from scipy.io import loadmat
from scipy.signal import resample_poly
HERE = os.path.dirname(os.path.abspath(__file__))
E4 = os.path.join(HERE, "..", "04_online_weight_learning"); E1 = os.path.join(HERE, "..", "01_cwru_zero_data")
sys.path[:0] = [E4, E1]
import handnet
from common import dataset, feedback_idx, bal_acc, CLASSES
import edits.iter3 as it3
from final_eval import train_head, train_cnn
from ft_experiment import spectra
torch.set_num_threads(2)

VIT = os.environ.get("VIT_DIR", os.path.join(HERE, "..", "..", "data", "VIT-SpectraQuest"))
CODE = {"HB": 0, "IRF": 1, "BF": 2, "ORF": 3}
WIN = handnet.WIN


def load_vit():
    X, y, rpm = [], [], []
    for f in sorted(glob.glob(f"{VIT}/*_0gms.mat")):
        c, r = os.path.basename(f).split("_")[:2]
        if c not in CODE: continue
        s = loadmat(f)["Data1_AI_3_Zaxis"].ravel().astype(np.float64)
        s = resample_poly(s - s.mean(), 15, 4).astype(np.float32)        # 12,8 -> 48 kHz
        for i in range(len(s) // WIN):
            X.append(s[i * WIN:(i + 1) * WIN]); y.append(CODE[c]); rpm.append(int(r))
    return np.stack(X), np.array(y), np.array(rpm)


def set_geometry(nb, dball, dpitch):
    handnet.NB, handnet.DBALL, handnet.DPITCH = nb, dball, dpitch


def gather_fixed(r, S):
    """Matriz de selección de bins de HandNet para la geometría actual, con S ranuras fijas."""
    fr = r / 60.0; F = len(handnet.FGRID); tpl = handnet.templates(); rows = []
    for c in ["IR", "B", "OR"]:
        for mult, _ in tpl[c]:
            f0 = mult * fr; idx = np.where(np.abs(handnet.FGRID - f0) <= 0.01 * f0 + 1.0)[0]
            for q in range(S):
                g = np.zeros(F); g[idx[min(q, len(idx) - 1)]] = 1.0; rows.append(g)
    return torch.tensor(np.array(rows), dtype=torch.float32)


def predict(make, X, rpm):
    p = np.zeros(len(X), int)
    for r in np.unique(rpm):
        m = rpm == r; net = make(int(r))
        i = np.where(m)[0]
        with torch.no_grad():
            for j in range(0, len(i), 64):
                ii = i[j:j + 64]; p[ii] = net(torch.tensor(X[ii][:, None])).argmax(1).numpy()
    return p


def report(name, y, p):
    r = {"balanced_acc": bal_acc(y, p), "per_class": {CLASSES[c]: float(np.mean(p[y == c] == c)) for c in range(4)},
         "false_alarms": f"{int(((p > 0) & (y == 0)).sum())}/{int((y == 0).sum())}"}
    print(f"{name:34s} {100*r['balanced_acc']:5.1f}  " + " ".join(f"{k}:{100*v:4.0f}" for k, v in r["per_class"].items()) + f"  FA {r['false_alarms']}", flush=True)
    return r


if __name__ == "__main__":
    # --- entrenamiento por gradiente en CWRU (geometría CWRU), igual que en el exp. 04 ---
    Xc, yc, rc, _, _ = dataset(); tr = feedback_idx(0)
    Zc = spectra(Xc[tr]).astype(np.float32)
    idx = np.arange(len(tr))
    heads = {nm: [train_head(Zc, yc[tr], rc[tr], idx, use, s) for s in range(5)] for nm, use in [("hand_ft", True), ("residual_only", False)]}
    cnns = [train_cnn(Xc, yc, tr, s) for s in range(5)]
    # --- máquina nueva ---
    Xv, yv, rv = load_vit(); print("VIT:", len(yv), "ventanas", np.bincount(yv), "rpm", np.unique(rv), flush=True)
    set_geometry(8, 0.34, 1.49)
    res = {"n": int(len(yv)), "per_class_n": np.bincount(yv).tolist()}
    res["v1"] = report("LLM v1 (solo geometría)", yv, predict(handnet.HandNet, Xv, rv))
    res["iter3"] = report("LLM iter3 (solo geometría)", yv, predict(it3.Iter3, Xv, rv))
    # línea base sana por velocidad: nivel A de las ventanas sanas (sin usar etiquetas de avería)
    base = {}
    for r in np.unique(rv):
        net = it3.Iter3(int(r), a0=0.0, k=1.0)
        with torch.no_grad():
            A, _ = net.features(torch.tensor(Xv[(rv == r) & (yv == 0)][:, None]))
        base[int(r)] = float(A.median())
    print("línea base sana A:", base)
    rel = lambda r: it3.Iter3(r, a0=it3.A0 / 0.0466 * base[r], k=it3.K * 0.0466 / base[r])
    res["iter3_baseline"] = report("LLM iter3 + línea base sana", yv, predict(rel, Xv, rv))
    res["healthy_baseline_A"] = base
    # gradiente
    Zv = spectra(Xv).astype(np.float32)
    for nm, hs in heads.items():
        accs = []
        for h in hs:
            h.G = {int(r): gather_fixed(int(r), h.S) for r in np.unique(rv)}
            p = np.zeros(len(yv), int)
            with torch.no_grad():
                for r in np.unique(rv):
                    m = rv == r; p[m] = h(torch.tensor(Zv[m]), int(r)).argmax(1).numpy()
            accs.append(report(f"gradiente {nm}", yv, p))
        res[nm] = accs
    accs = []
    for net, mu, sd in cnns:
        with torch.no_grad():
            p = np.concatenate([net((torch.tensor(Xv[i:i+128][:, None]) - mu) / sd).argmax(1).numpy() for i in range(0, len(Xv), 128)])
        accs.append(report("gradiente cnn", yv, p))
    res["cnn"] = accs
    json.dump(res, open(os.path.join(HERE, "results_pilot_vit.json"), "w"), indent=1)


def fair_baseline_variant():
    """Control de equidad: TODOS los métodos reciben la misma línea base sana, reescalando la señal
    de la máquina nueva para que sus ventanas sanas tengan el nivel de las sanas de CWRU."""
    Xc, yc, rc, _, _ = dataset(); tr = feedback_idx(0)
    cnns = [train_cnn(Xc, yc, tr, s) for s in range(5)]
    Xv, yv, rv = load_vit(); set_geometry(8, 0.34, 1.49)
    base = json.load(open(os.path.join(HERE, "results_pilot_vit.json")))["healthy_baseline_A"]
    Xs = Xv.copy()
    for r in np.unique(rv): Xs[rv == r] *= 0.0466 / base[str(int(r))]
    out = {"iter3_scaled": report("LLM iter3, señal reescalada", yv, predict(it3.Iter3, Xs, rv))}
    accs = []
    for net, mu, sd in cnns:
        with torch.no_grad():
            p = np.concatenate([net((torch.tensor(Xs[i:i+128][:, None]) - mu) / sd).argmax(1).numpy() for i in range(0, len(Xs), 128)])
        accs.append(report("gradiente cnn, señal reescalada", yv, p))
    out["cnn_scaled"] = accs
    json.dump(out, open(os.path.join(HERE, "results_pilot_vit_baseline.json"), "w"), indent=1)
