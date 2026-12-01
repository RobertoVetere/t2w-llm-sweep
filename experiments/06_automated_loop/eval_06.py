"""Evaluación única del exp. 06 (ver PROTOCOL.md). Se ejecuta una vez, al terminar el bucle de los 5 sorteos.

Para cada sorteo k = 1..5 y cada máquina de destino:
  - red final del bucle (sin y con línea base sana), v1,
  - gradiente con los 20 casos del sorteo: red escrita + ajuste, corrección lineal, CNN (sin y con línea base); 5 semillas.
Salida: results.json (todo) y summary.md.
"""
import os, sys, json, numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "05_cross_machine")]
import harness as H                                                   # noqa: E402
import pilot_vit as PV                                                # noqa: E402
from targets import TARGETS                                           # noqa: E402
from common import dataset, feedback_idx, bal_acc, CLASSES            # noqa: E402
import edits.iter3 as it3                                             # noqa: E402
handnet = H.handnet
torch.set_num_threads(int(os.environ.get("T2W_THREADS", "4")))
DRAWS = [1, 2, 3, 4, 5]
CWRU_GEOM = (handnet.NB, handnet.DBALL, handnet.DPITCH)
A_HEALTHY_CWRU = 0.0466


BATCH = 256                                                           # por lotes, para no agotar la memoria


def level_A(X):
    """Nivel A (media de |x| bajo 5,5 kHz): no depende de la geometría ni de la velocidad. Se mide siempre con la red
    construida con la geometría de CWRU, para que la construcción no falle con otras geometrías."""
    cur = (handnet.NB, handnet.DBALL, handnet.DPITCH); PV.set_geometry(*CWRU_GEOM)
    net = it3.Iter3(1750, a0=0.0, k=1.0); out = []
    PV.set_geometry(*cur)
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            out.append(net.features(torch.tensor(X[i:i + BATCH][:, None]))[0].numpy())
    return np.concatenate(out)


def spectra(X):
    """El frente de v1 (filtros, Fourier, normalización) no depende de la geometría: se construye con la de CWRU."""
    cur = (handnet.NB, handnet.DBALL, handnet.DPITCH); PV.set_geometry(*CWRU_GEOM)
    out = np.concatenate([PV.spectra(X[i:i + BATCH]) for i in range(0, len(X), BATCH)])
    PV.set_geometry(*cur); return out


def metrics(y, p):
    present = [c for c in range(4) if (y == c).any()]
    return {"balanced_acc": float(np.mean([np.mean(p[y == c] == c) for c in present])),
            "per_class": {CLASSES[c]: float(np.mean(p[y == c] == c)) for c in present},
            "false_alarm_rate": float(np.mean(p[y == 0] > 0)) if (y == 0).any() else None}


FAILS = []                                                            # (red, velocidad, motivo, ventanas)


def predict_net(make, X, rpm, tag=""):
    """Regla común (ver PROTOCOL.md): si la red no se puede construir a una velocidad, o da logits no finitos en una
    ventana, se cuenta como que no da alarma (predice 'sana'), como un sistema desplegado que falla."""
    p = np.zeros(len(X), int)
    for r in np.unique(rpm):
        m = np.where(rpm == r)[0]
        try:
            make(int(r))
        except Exception as e:                                       # noqa: BLE001
            FAILS.append((tag, int(r), "no se construye: " + repr(e)[:80], int(len(m)))); continue
        for i in range(0, len(m), BATCH):
            ii = m[i:i + BATCH]; _, lg = H.run(make, X[ii], rpm[ii])
            bad = ~np.isfinite(lg).all(1)
            q = lg.argmax(1); q[bad] = 0; p[ii] = q
            if bad.any(): FAILS.append((tag, int(r), "logits no finitos", int(bad.sum())))
    return p


def main():
    Xc, yc, rc, _, _ = dataset()
    out = {"draws": DRAWS, "targets": {}}
    loops = {k: H.final_net_path(k) for k in DRAWS}
    out["loop_final"] = {k: os.path.relpath(v, HERE) if v else None for k, v in loops.items()}
    # entrenamiento por gradiente (geometría CWRU) para cada sorteo
    grad = {}
    for k in DRAWS:
        tr = feedback_idx(k); Zc = spectra(Xc[tr]).astype(np.float32); idx = np.arange(len(tr))
        g = {"hand_ft": [], "residual_only": [], "cnn": []}
        for s in range(5):
            np.random.seed(s); g["hand_ft"].append(PV.train_head(Zc, yc[tr], rc[tr], idx, True, s))
            np.random.seed(s); g["residual_only"].append(PV.train_head(Zc, yc[tr], rc[tr], idx, False, s))
            np.random.seed(s); g["cnn"].append(PV.train_cnn(Xc, yc, tr, s))
        grad[k] = g
        print(f"gradiente entrenado, sorteo {k}", flush=True)
    for tname, loader in TARGETS.items():
        T = loader()
        geom = T["geom"] or CWRU_GEOM
        PV.set_geometry(*geom)
        te = ~T["base"]
        X, y, rpm, cond = T["X"], T["y"], T["rpm"], T["cond"]
        scale = np.ones(len(y), np.float32)
        if T["base"].any():
            for c in np.unique(cond):
                Ab = float(np.median(level_A(X[(cond == c) & T["base"]])))
                scale[cond == c] = A_HEALTHY_CWRU / Ab
        X = X[te]; del T["X"]
        Xs = X * scale[te][:, None]
        y, rpm = y[te], rpm[te]
        has_base = bool(T["base"].any())
        R = {"n": int(len(y)), "per_class_n": np.bincount(y, minlength=4).tolist(), "geometry": list(geom),
             "v1": metrics(y, predict_net(handnet.HandNet, X, rpm, f"{tname}/v1")), "draws": {}}
        Z = spectra(X).astype(np.float32)
        for k in DRAWS:
            D = {}
            if loops[k]:
                Net = H.load_net(loops[k])
                D["loop"] = metrics(y, predict_net(Net, X, rpm, f"{tname}/draw{k}"))
                if has_base:
                    D["loop_baseline"] = metrics(y, predict_net(Net, Xs, rpm, f"{tname}/draw{k}/baseline"))
            for nm in ("hand_ft", "residual_only"):
                D[nm] = []
                for h in grad[k][nm]:
                    h.G = {int(r): PV.gather_fixed(int(r), h.S) for r in np.unique(rpm)}
                    p = np.zeros(len(y), int)
                    with torch.no_grad():
                        for r in np.unique(rpm):
                            m = rpm == r; p[m] = h(torch.tensor(Z[m]), int(r)).argmax(1).numpy()
                    D[nm].append(metrics(y, p))
            for tag, XX in ([("cnn", X), ("cnn_baseline", Xs)] if has_base else [("cnn", X)]):
                D[tag] = []
                for net, mu, sd in grad[k]["cnn"]:
                    with torch.no_grad():
                        p = np.concatenate([net((torch.tensor(XX[i:i + 256][:, None]) - mu) / sd).argmax(1).numpy()
                                            for i in range(0, len(XX), 256)])
                    D[tag].append(metrics(y, p))
            R["draws"][k] = D
        # resumen: media sobre sorteos (y semillas para el gradiente)
        def mean_of(key):
            vals = []
            for k in DRAWS:
                v = R["draws"][k].get(key)
                if v is None: continue
                vals.append(np.mean([x["balanced_acc"] for x in v]) if isinstance(v, list) else v["balanced_acc"])
            return (float(np.mean(vals)), float(np.std(vals))) if vals else None
        S = {key: mean_of(key) for key in ("loop", "loop_baseline", "hand_ft", "residual_only", "cnn", "cnn_baseline")}
        S["v1"] = (R["v1"]["balanced_acc"], 0.0)
        grads = {kk: S[kk][0] for kk in ("hand_ft", "residual_only", "cnn", "cnn_baseline") if S.get(kk)}
        S["best_gradient"] = max(grads, key=grads.get)
        R["summary"] = S
        if tname == "T1_cwru_test2":
            R["H2"] = S["loop"][0] >= S["hand_ft"][0] - 0.05
        else:
            R["H1"] = S["loop_baseline"][0] > grads[S["best_gradient"]]
            R["H3"] = S["v1"][0] > grads[S["best_gradient"]]
        out["targets"][tname] = R
        out["failures"] = FAILS
        del T, X, Xs, Z
        print(tname, json.dumps({k: v for k, v in S.items()}), {h: R.get(h) for h in ("H1", "H2", "H3") if h in R}, flush=True)
        json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    PV.set_geometry(*CWRU_GEOM)


if __name__ == "__main__":
    main()
