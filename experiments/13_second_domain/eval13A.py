"""Exp. 13, protocolo v2, parte A: la red de física (current_v1.py), sin datos ni casos, en LIMAN-C y WEG,
frente a una CNN supervisada con todo MCC5. Ver PROTOCOL_v2.md.   python eval13A.py  -> resultsA.json"""
import os, sys, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import harness13 as H, data13 as D                                     # noqa: E402
Q = 95; NB = 10000
R = np.arange(0.80, 1.2000001, 0.001)


def zrep(X):
    """Fase A, Hann, relleno por 8, dB respecto a la fundamental (pico mayor entre 10 y 80 Hz), en r = f/f1."""
    out = np.zeros((len(X), len(R)), np.float32)
    for i, x in enumerate(X[:, 0].astype(np.float64)):
        n = 8 * len(x); F = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n)); f = np.fft.rfftfreq(n, 1 / D.FS)
        s = (f > 10) & (f < 80); j = np.where(s)[0][np.argmax(F[s])]
        out[i] = np.interp(R * f[j], f, 20 * np.log10(np.maximum(F, 1e-12) / F[j]))
    return out


class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Sequential(torch.nn.Conv1d(1, 8, 9, padding=4), torch.nn.ReLU(), torch.nn.Conv1d(8, 16, 9, padding=4), torch.nn.ReLU())
        self.l = torch.nn.Linear(16, 4)

    def forward(self, z):
        return self.l(self.c(z[:, None]).amax(-1))


def train_cnn(Z, y, seed, steps=1000):
    torch.manual_seed(seed); m = CNN(); opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-2)
    w = torch.tensor(len(y) / (4 * np.bincount(y, minlength=4)), dtype=torch.float32)
    Zt, yt = torch.tensor(Z), torch.tensor(y)
    for _ in range(steps):
        opt.zero_grad(); torch.nn.functional.cross_entropy(m(Zt), yt, weight=w).backward(); opt.step()
    return m


def decide(L, cond, base, calibrated):                                  # regla del exp. 09
    m = L[:, 1:].max(1) - L[:, 0]; tau = np.zeros(len(L))
    if calibrated:
        for c in np.unique(cond):
            sel = (cond == c) & base
            tau[cond == c] = max(0.0, float(np.percentile(m[sel], Q))) if sel.any() else 0.0
    return np.where(m > tau, 1 + L[:, 1:].argmax(1), 0)


def auc(pos, neg):
    s = np.r_[pos, neg]; r = s.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def scores(Ls, y, cond, base, test, extra):
    """Ls: lista de matrices de logits (1 para v1, 5 para la CNN). y: 0 sano, 1 barra rota, otro = otras clases."""
    out = {}
    for cal in (True, False):
        P = [decide(L, cond, base, cal) for L in Ls]; key = "cal" if cal else "uncal"
        h = test & (y == 0); b = test & (y == 1)
        ba = lambda p, ih, ib: 0.5 * ((p[ih] == 0).mean() + (p[ib] == 1).mean())
        out[key] = dict(bal_acc=float(np.mean([ba(p, h, b) for p in P])), healthy_ok=float(np.mean([(p[h] == 0).mean() for p in P])),
                        brb_hit=float(np.mean([(p[b] == 1).mean() for p in P])),
                        pred_counts_healthy=np.bincount(P[0][h], minlength=4).tolist(), pred_counts_brb=np.bincount(P[0][b], minlength=4).tolist())
        for name, sel in extra.items():
            out[key][f"brb_alarm_{name}"] = float(np.mean([(p[sel] == 1).mean() for p in P])) if sel.any() else None
            out[key][f"any_alarm_{name}"] = float(np.mean([(p[sel] != 0).mean() for p in P])) if sel.any() else None
    h = test & (y == 0); b = test & (y == 1)
    out["auc_brb_margin"] = float(np.mean([auc((L[:, 1] - L[:, 0])[b], (L[:, 1] - L[:, 0])[h]) for L in Ls]))
    return out, [decide(L, cond, base, True) for L in Ls]


def boot(Pv, Pc, y, test, seed=0):
    """IC 95 % por remuestreo de grabaciones (dentro de sano y de barra rota) de v1 y de v1 - CNN (media de semillas)."""
    rng = np.random.default_rng(seed); h = np.where(test & (y == 0))[0]; b = np.where(test & (y == 1))[0]
    ba = lambda p, ih, ib: 0.5 * ((p[ih] == 0).mean() + (p[ib] == 1).mean())
    v, dlt = [], []
    for _ in range(NB):
        ih = rng.choice(h, len(h)); ib = rng.choice(b, len(b)); a = ba(Pv, ih, ib)
        v.append(a); dlt.append(a - np.mean([ba(p, ih, ib) for p in Pc]))
    return dict(v1=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                v1_minus_cnn=[float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))])


def main():
    v1 = H.load_module(os.path.join(HERE, "current_v1.py")).Net
    d = D.mcc5(); s = d["y"] >= 0; Zm = zrep(d["X"][s]); ym = d["y"][s]
    cnns = [train_cnn(Zm, ym, k) for k in range(5)]; print("CNN entrenadas con", len(ym), "ventanas de MCC5", flush=True)
    cnn_logits = lambda Z: [m(torch.tensor(Z)).detach().double().numpy() for m in cnns]
    res = {}
    # --- LIMAN-C
    L = D.liman(); y = L["y"]; load = L["load"]; base = np.zeros(len(y), bool)
    for l in np.unique(load):
        g = np.where((y == 0) & (load == l))[0]; g = g[np.argsort(L["rid"][g])]; base[g[:len(g) // 2]] = True
    Lv = H.run(v1, L["X"], D.MACHINES["liman"]); Lc = cnn_logits(zrep(L["X"]))
    for part, loads in (("principal_60_100", (60, 80, 100)), ("todas_cargas", (0, 20, 40, 60, 80, 100))):
        test = np.isin(load, loads) & ~base & (y >= 0) | (np.isin(load, loads) & (y < 0))
        extra = {"G3_bearing": test & (y == -2), "G4_interturn": test & (y == -3)}
        sv, Pv = scores([Lv], y, load, base, test, extra); sc, Pc = scores(Lc, y, load, base, test, extra)
        res[f"LIMANC_{part}"] = dict(v1=sv, cnn_mcc5=sc, n_test_healthy=int((test & (y == 0)).sum()), n_test_brb=int((test & (y == 1)).sum()),
                                     ci=boot(Pv[0], Pc, y, test)); print("LIMAN-C", part, json.dumps(res[f"LIMANC_{part}"]["v1"]["cal"]), flush=True)
    # --- WEG
    W = D.weg(); dep = W["depth"]; load = W["load"]; yW = np.where(dep == 0, 0, np.where(dep == 10, 1, -1))
    base = (dep == 0) & (W["rec"] <= 25)
    Lv = H.run(v1, W["X"], D.MACHINES["weg"]); Lc = cnn_logits(zrep(W["X"]))
    for part, loads in (("principal_50_75", (50, 75)), ("carga_0", (0,))):
        test = np.isin(load, loads) & ~base
        extra = {f"{k}mm": test & (dep == k) for k in range(1, 10)}
        sv, Pv = scores([Lv], yW, load, base, test, extra); sc, Pc = scores(Lc, yW, load, base, test, extra)
        res[f"WEG_{part}"] = dict(v1=sv, cnn_mcc5=sc, n_test_healthy=int((test & (yW == 0)).sum()), n_test_brb=int((test & (yW == 1)).sum()),
                                  ci=boot(Pv[0], Pc, yW, test)); print("WEG", part, json.dumps(res[f"WEG_{part}"]["v1"]["cal"]), flush=True)
    json.dump(res, open(os.path.join(HERE, "resultsA.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
