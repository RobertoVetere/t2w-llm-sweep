"""Arnés del bucle automático (exp. 06). Ver PROTOCOL.md.

Uso:
  python harness.py prepare K        crea runs/draw_K con los 20 casos del sorteo K, v1 y su informe de fallos
  python harness.py prompt K IT      imprime el prompt fijo de la iteración IT para el sorteo K
  python harness.py check K IT       comprueba las reglas en iterIT.py, ejecuta la red y escribe report_iterIT.md
  python harness.py status           estado de todos los sorteos

El agente de cada iteración solo ve su sandbox. El arnés es lo único que conoce el resto del repositorio.
"""
import os, re, sys, json, shutil, importlib.util, numpy as np, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
E4 = os.path.join(HERE, "..", "04_online_weight_learning")
E1 = os.path.join(HERE, "..", "01_cwru_zero_data")
sys.path[:0] = [E4, E1]
import handnet                                                     # noqa: E402
from common import dataset, feedback_idx, bal_acc, CLASSES, FGRID, BANDS, NPH, fault_orders  # noqa: E402

RUNS = os.path.join(HERE, "runs")
MAX_ITERS = 2
BANNED = [r"backward\(", r"torch\.optim", r"\.fit\(", r"lstsq", r"linalg\.solve", r"minimize", r"curve_fit",
          r"sklearn", r"autograd", r"requires_grad\s*=\s*True", r"polyfit", r"np\.load", r"torch\.load",
          r"open\(", r"cases\.npz", r"pickle"]
ORD = np.arange(0.2, 20.0, 0.02)


def sandbox(k):
    return os.path.join(RUNS, f"draw_{k}")


def load_net(path):
    """Importa la red de un fichero del agente usando el módulo handnet real como t2w_base (para poder cambiar la geometría)."""
    sys.modules["t2w_base"] = handnet
    name = "agent_" + re.sub(r"\W", "_", os.path.relpath(path, HERE))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.Net


def final_net_path(k):
    sb = sandbox(k); last = None
    for it in range(1, MAX_ITERS + 1):
        p = os.path.join(sb, f"iter{it}.py")
        if os.path.exists(p) and os.path.exists(os.path.join(sb, f"report_iter{it}.md")):
            last = p
    return last


def env_spectra(X):
    net = handnet.HandNet(1750)
    with torch.no_grad():
        x = torch.tensor(X[:, None])
        e = net.pool(net.absum(torch.relu(net.fb(x))))
        z = torch.relu(net.fourier(e)); B, K, _ = z.shape
        m = nn.functional.max_pool1d(z.view(B * K, 1, -1), NPH, NPH).view(B, K, net.F)
        return net.norm(m).numpy()


def run(make, X, rpm):
    p, logits = np.zeros(len(X), int), np.zeros((len(X), 4))
    with torch.no_grad():
        for r in np.unique(rpm):
            m = np.where(rpm == r)[0]; net = make(int(r)); net.eval()
            out = net(torch.tensor(X[m][:, None])).numpy()
            assert out.shape == (len(m), 4), f"la red devuelve {out.shape}, se esperaba ({len(m)}, 4)"
            logits[m] = out; p[m] = out.argmax(1)
    return p, logits


def write_report(k, name, make):
    X, y, rpm, size, _ = dataset(); idx = feedback_idx(k)
    Xf, t, rf, sf = X[idx], y[idx], rpm[idx], size[idx]
    p, lg = run(make, Xf, rf)
    o = fault_orders()
    marks = {"BPFO": o["bpfo"], "2xBPFO": 2 * o["bpfo"], "BPFI": o["bpfi"], "BSF": o["bsf"], "2xBSF": 2 * o["bsf"],
             "FTF": o["ftf"], "1x shaft": 1.0, "2x shaft": 2.0}
    out = [f"# Failure report: network `{name}` on the 20 feedback cases (draw {k})\n",
           f"Balanced accuracy on the 20 cases: {bal_acc(t, p):.2f}\n", "## Confusion matrix (rows = true, columns = predicted)\n",
           "| | " + " | ".join(CLASSES) + " |\n|---|" + "---|" * 4]
    for c in range(4):
        out.append(f"| {CLASSES[c]} | " + " | ".join(str(int(((t == c) & (p == d)).sum())) for d in range(4)) + " |")
    out.append("\nReference orders (multiples of shaft speed): " + ", ".join(f"{a}={v:.3f}" for a, v in marks.items()) + "\n")
    Z = env_spectra(Xf)
    for c in range(4):
        sel = np.where(t == c)[0]
        out.append(f"\n## True class: {CLASSES[c]} ({len(sel)} windows; fault sizes in mils: {sorted(set(sf[sel].tolist()))})")
        zo = np.zeros((len(sel), len(BANDS), len(ORD)))
        for i, j in enumerate(sel):
            for b in range(len(BANDS)):
                zo[i, b] = np.interp(ORD * rf[j] / 60.0, FGRID, Z[j, b])
        mean = zo.mean(0)
        out.append("| Band (Hz) | mean max z | z at " + " / ".join(marks) + " |\n|---|---|---|")
        for b, (lo, hi) in enumerate(BANDS):
            vals = [f"{mean[b][np.abs(ORD - v) <= max(0.03, 0.01 * v)].max():.1f}" for v in marks.values()]
            out.append(f"| {lo}-{hi} | {Z[sel, b].max(1).mean():.1f} | " + " / ".join(vals) + " |")
        cons = [f"{a} {np.mean(zo[:, :, np.abs(ORD - v) <= max(0.03, 0.01 * v)].max(2).max(1) > 3):.0%}" for a, v in marks.items()]
        out.append("Windows with a z>3 peak in some band: " + ", ".join(cons))
    out.append("\n## Per window\n\n| # | true | predicted | size | rpm | logits N/IR/B/OR |\n|---|---|---|---|---|---|")
    for i in range(len(idx)):
        out.append(f"| {i} | {CLASSES[t[i]]} | {CLASSES[p[i]]} | {sf[i]} | {rf[i]} | " + " / ".join(f"{v:.2f}" for v in lg[i]) + " |")
    txt = "\n".join(out)
    open(os.path.join(sandbox(k), f"report_{name}.md"), "w").write(txt)
    return bal_acc(t, p)


def prepare(k):
    sb = sandbox(k); os.makedirs(sb, exist_ok=True)
    X, y, rpm, _, _ = dataset(); idx = feedback_idx(k)
    np.savez(os.path.join(sb, "cases.npz"), X=X[idx].astype(np.float32), y=y[idx], rpm=rpm[idx])
    shutil.copy(os.path.join(E1, "handnet.py"), os.path.join(sb, "t2w_base.py"))
    acc = write_report(k, "v1", handnet.HandNet)
    print(f"draw {k}: sandbox listo, v1 en los 20 casos = {acc:.2f}")


def prompt(k, it):
    s = open(os.path.join(HERE, "PROMPT.md")).read()
    stop = ("If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of "
            f"`iter{it}.py`.") if it > 1 else ""
    return s.replace("{ITER}", str(it)).replace("{SANDBOX}", os.path.abspath(sandbox(k))).replace("{STOP_CLAUSE}", stop)


def check(k, it):
    sb = sandbox(k); path = os.path.join(sb, f"iter{it}.py")
    log = {"draw": k, "iter": it}
    if not os.path.exists(path):
        log["status"] = "stop" if os.path.exists(os.path.join(sb, "STOP.md")) else "missing"
    else:
        src = open(path).read()
        bad = [b for b in BANNED if re.search(b, src)]
        if bad:
            log.update(status="rejected", banned=bad)
        elif "fault_orders" not in src:
            log.update(status="rejected", reason="no usa t2w_base.fault_orders()")
        else:
            try:
                log["acc_20_cases"] = write_report(k, f"iter{it}", load_net(path)); log["status"] = "accepted"
            except Exception as e:                                   # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(sb, f"check_iter{it}.json"), "w"), indent=1)
    print(json.dumps(log))
    return log


def status():
    for d in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
        sb = os.path.join(RUNS, d)
        checks = [json.load(open(os.path.join(sb, f))) for f in sorted(os.listdir(sb)) if f.startswith("check_iter")]
        print(d, [(c["iter"], c["status"], c.get("acc_20_cases")) for c in checks], "final:", final_net_path(int(d.split("_")[1])))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare": prepare(int(sys.argv[2]))
    elif cmd == "prompt": print(prompt(int(sys.argv[2]), int(sys.argv[3])))
    elif cmd == "check": check(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "status": status()
