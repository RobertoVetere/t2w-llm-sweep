"""Evaluación única de la prueba limpia HAUST-LDV (ver PROTOCOL_HAUST.md). Congelado antes de descargar los datos."""
import os, sys, json, glob, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_vit as pv
from pilot_vit import handnet, it3, dataset, feedback_idx, train_head, train_cnn, spectra, report, predict, set_geometry, gather_fixed
HAUST = os.environ.get("HAUST_DIR", os.path.join(HERE, "..", "..", "data", "HAUST-LDV"))
FS, WIN, RPM = 48000, handnet.WIN, 1804
CODE = {"H": 0, "I": 1, "R": 2, "O": 3}


def load_haust():
    X, y, load, size, base = [], [], [], [], []
    for f in sorted(glob.glob(f"{HAUST}/*.csv")):
        b = os.path.basename(f)[:-4]; ld, st = b.split("-")
        # Desviación documentada en PROTOCOL_HAUST.md: CSV con ';' y columnas time;side1;env1 -> se usa side1 (la señal).
        v = np.loadtxt(f, delimiter=";", skiprows=1, usecols=1)
        v = v - v.mean()
        acc = (np.diff(v, prepend=v[0]) * FS).astype(np.float32)
        n = len(acc) // WIN; c = CODE[st[0]]; sz = 0 if c == 0 else int(st[1:])
        for i in range(n):
            X.append(acc[i * WIN:(i + 1) * WIN]); y.append(c); load.append(ld); size.append(sz)
            base.append(c == 0 and i < n // 4)
    return np.stack(X), np.array(y), np.array(load), np.array(size), np.array(base)


def by(name, mask, y, p):
    return {k: pv.bal_acc(y[mask == k], p[mask == k]) for k in np.unique(mask)}


if __name__ == "__main__":
    torch.set_num_threads(2)
    Xc, yc, rc, _, _ = dataset(); tr = feedback_idx(0); Zc = spectra(Xc[tr]).astype(np.float32); idx = np.arange(len(tr))
    heads = {}
    for nm, use in [("hand_ft", True), ("residual_only", False)]:
        heads[nm] = []
        for s in range(5):
            np.random.seed(s); heads[nm].append(train_head(Zc, yc[tr], rc[tr], idx, use, s))
    cnns = []
    for s in range(5):
        np.random.seed(s); cnns.append(train_cnn(Xc, yc, tr, s))
    X, y, load, size, isbase = load_haust()
    set_geometry(9, 0.375, 1.811)
    # línea base por carga y reescalado
    Xs = X.copy(); basel = {}
    for ld in np.unique(load):
        m = (load == ld) & isbase
        with torch.no_grad():
            A, _ = it3.Iter3(RPM, a0=0.0, k=1.0).features(torch.tensor(X[m][:, None]))
        basel[ld] = float(A.median()); Xs[load == ld] *= 0.0466 / basel[ld]
    te = ~isbase; X, Xs, y, load, size = X[te], Xs[te], y[te], load[te], size[te]
    rpm = np.full(len(y), RPM)
    res = {"n": int(len(y)), "per_class_n": np.bincount(y).tolist(), "baseline_A": basel}
    print("HAUST test windows:", len(y), np.bincount(y), flush=True)
    for nm, mk, XX in [("iter3_baseline", it3.Iter3, Xs), ("v1", handnet.HandNet, X), ("iter3_raw", it3.Iter3, X)]:
        p = predict(mk, XX, rpm); res[nm] = report(nm, y, p); res[nm]["by_load"] = by(nm, load, y, p)
        res[nm]["by_size_correct"] = {int(s): float(np.mean(p[size == s] == y[size == s])) for s in np.unique(size)}
    Z = spectra(X).astype(np.float32)
    for nm, hs in heads.items():
        res[nm] = []
        for h in hs:
            h.G = {RPM: gather_fixed(RPM, h.S)}
            with torch.no_grad(): p = h(torch.tensor(Z), RPM).argmax(1).numpy()
            res[nm].append(report(nm, y, p))
    for tag, XX in [("cnn_raw", X), ("cnn_baseline", Xs)]:
        res[tag] = []
        for net, mu, sd in cnns:
            with torch.no_grad():
                p = np.concatenate([net((torch.tensor(XX[i:i+128][:, None]) - mu) / sd).argmax(1).numpy() for i in range(0, len(XX), 128)])
            res[tag].append(report(tag, y, p))
    summ = {k: (float(np.mean([r["balanced_acc"] for r in v])) if isinstance(v, list) else v["balanced_acc"]) for k, v in res.items() if k in ("iter3_baseline", "v1", "iter3_raw", "hand_ft", "residual_only", "cnn_raw", "cnn_baseline")}
    best_grad = max(summ[k] for k in ("hand_ft", "residual_only", "cnn_raw", "cnn_baseline"))
    res["summary"] = summ; res["H1"] = summ["iter3_baseline"] > best_grad; res["H2"] = summ["iter3_baseline"] > 0.35
    print(json.dumps(summ, indent=1), "H1", res["H1"], "H2", res["H2"])
    json.dump(res, open(os.path.join(HERE, "results_haust.json"), "w"), indent=1)
