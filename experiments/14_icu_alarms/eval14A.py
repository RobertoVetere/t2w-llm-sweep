"""Exp. 14, parte A: la red de fisiología (icu_v1.py), sin datos, en la prueba oficial de VTaC (T1) y en el Holter limpio
(T2), frente a una CNN entrenada con las 749 alarmas de la reserva. Ver PROTOCOL.md.  python eval14A.py -> resultsA.json
Preprocesado de la CNN: submuestreo a 125 Hz y, en cada ventana, cada canal disponible centrado y dividido por su
desviación típica (los canales ausentes quedan a cero)."""
import os, sys, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import harness14 as H, data14 as D                                     # noqa: E402
NB = 10000


def prep(X):
    Z = X[:, :, ::2].astype(np.float32).copy(); m = np.abs(Z).max(2, keepdims=True) > 0
    Z = (Z - Z.mean(2, keepdims=True)) / (Z.std(2, keepdims=True) + 1e-6); return np.where(m, Z, 0).astype(np.float32)


class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__(); A = torch.nn
        self.c = A.Sequential(A.Conv1d(4, 16, 7, 2, 3), A.ReLU(), A.Conv1d(16, 32, 7, 2, 3), A.ReLU(), A.Conv1d(32, 64, 7, 2, 3), A.ReLU())
        self.l = A.Linear(64, 2)

    def forward(self, x): return self.l(self.c(x).amax(-1))


def train_cnn(Z, y, seed, epochs=30, steps=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = CNN(); opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-3)
    w = torch.tensor(len(y) / (2 * np.maximum(np.bincount(y, minlength=2), 1)), dtype=torch.float32)
    it = range(steps) if steps else range(epochs * int(np.ceil(len(y) / 64)))
    for _ in it:
        b = rng.choice(len(y), min(64, len(y)), replace=False)
        opt.zero_grad(); torch.nn.functional.cross_entropy(m(torch.tensor(Z[b])), torch.tensor(y[b]), weight=w).backward(); opt.step()
    return m.eval()


def cnn_logits(m, Z, L=None):
    with torch.no_grad():
        if L is None: return np.concatenate([m(torch.tensor(Z[i:i + 256])).numpy() for i in range(0, len(Z), 256)])
        out = np.zeros((len(Z), 2))
        for l in np.unique(L):
            j = np.where(L == l)[0]; ll = l // 2; out[j] = m(torch.tensor(Z[j][:, :, Z.shape[2] - ll:])).numpy()
        return out


def auc(pos, neg):
    s = np.r_[pos, neg]; r = s.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def t1_scores(L, y):
    p = L.argmax(1)
    return dict(bal=H.bal(y, p), sens=float((p[y == 1] == 1).mean()), suppressed=float((p[y == 0] == 0).mean()),
                auc=auc((L[:, 1] - L[:, 0])[y == 1], (L[:, 1] - L[:, 0])[y == 0]))


def main():
    v = D.vtac(); dev = v["split"] == "train"; te = v["split"] == "test"; y = v["y"]
    Net = H.load_module(os.path.join(HERE, "icu_v1.py")).Net
    Zv = prep(v["X"]); cnns = [train_cnn(Zv[dev], y[dev], s) for s in range(5)]; print("CNN entrenadas", flush=True)
    res = {}
    Lv = H.run(Net, v["X"][te]); Lc = [cnn_logits(m, Zv[te]) for m in cnns]; yt = y[te]
    res["T1"] = dict(v1=t1_scores(Lv, yt), cnn=[t1_scores(L, yt) for L in Lc], n_true=int(yt.sum()), n_false=int((yt == 0).sum()))
    rng = np.random.default_rng(0); pv = Lv.argmax(1); pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]; bs = {"bal": [], "sens": [], "sup": [], "diff": []}
    pc = [L.argmax(1) for L in Lc]
    for _ in range(NB):
        a = rng.choice(pos, len(pos)); b = rng.choice(neg, len(neg)); bv = 0.5 * ((pv[a] == 1).mean() + (pv[b] == 0).mean())
        bs["bal"].append(bv); bs["sens"].append((pv[a] == 1).mean()); bs["sup"].append((pv[b] == 0).mean())
        bs["diff"].append(bv - np.mean([0.5 * ((q[a] == 1).mean() + (q[b] == 0).mean()) for q in pc]))
    res["T1"]["ci"] = {k: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] for k, x in bs.items()}
    print("T1", json.dumps(res["T1"]["v1"]), "CNN bal", np.mean([s["bal"] for s in res["T1"]["cnn"]]), res["T1"]["ci"], flush=True)
    h = D.holter(); Lh = H.run_var(Net, h["X"], h["L"]); Zh = prep(h["X"]); Lhc = [cnn_logits(m, Zh, h["L"]) for m in cnns]
    cv = Lh.argmax(1) == 1; cc = [L.argmax(1) == 1 for L in Lhc]; out = {}
    for name, sel in [("all", np.ones(len(cv), bool)), ("Clean", h["cls"] == "Clean"), ("N1", h["cls"] == "N1"), ("N2", h["cls"] == "N2"),
                      ("Clean_N1", np.isin(h["cls"], ["Clean", "N1"]))]:
        out[name] = dict(n=int(sel.sum()), v1=float(cv[sel].mean()), cnn=float(np.mean([c[sel].mean() for c in cc])))
    for ev in ["None", "VPB", "V Couplet", "A. Fib.", "SVPB", "TachySV", "A. Flutter"]:
        sel = np.array([ev in e.split(" | ") or e == ev for e in h["events"]])
        out[f"event_{ev}"] = dict(n=int(sel.sum()), v1=float(cv[sel].mean()), cnn=float(np.mean([c[sel].mean() for c in cc])))
    sel = np.where(np.isin(h["cls"], ["Clean", "N1"]))[0]; d = []; vv = []
    for _ in range(NB):
        j = rng.choice(sel, len(sel)); vv.append(cv[j].mean()); d.append(cv[j].mean() - np.mean([c[j].mean() for c in cc]))
    out["ci_Clean_N1_v1"] = [float(np.percentile(vv, 2.5)), float(np.percentile(vv, 97.5))]
    out["ci_Clean_N1_v1_minus_cnn"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    jall = np.arange(len(cv)); dd = []
    for _ in range(NB):
        j = rng.choice(jall, len(jall)); dd.append(cv[j].mean() - np.mean([c[j].mean() for c in cc]))
    out["ci_all_v1_minus_cnn"] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
    res["T2"] = out; print("T2", json.dumps(out), flush=True)
    json.dump(res, open(os.path.join(HERE, "resultsA.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
