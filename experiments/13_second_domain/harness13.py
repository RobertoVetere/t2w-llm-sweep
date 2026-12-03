"""Arnés del exp. 13 (ver PROTOCOL.md). Sandboxes FUERA del repositorio (/tmp/wsp13); se copian al terminar.

  python harness13.py prepare_v1                 sandbox sin datos para escribir current_v1.py
  python harness13.py prompt_v1
  python harness13.py check_v1                   reglas, interfaz, marcas, y comprobación en MCC5 2000 rpm
  python harness13.py blind                      current_v1.py -> blind_BRB.py (borra el bloque BRB)
  python harness13.py prepare LLM SEED           LLM en {opus, sonnet}
  python harness13.py prompt  LLM SEED IT
  python harness13.py check   LLM SEED IT
"""
import os, sys, re, json, shutil, importlib.util, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "06_automated_loop")]
from harness import BANNED                                             # noqa: E402  misma lista que los exp. 06-11
import data13 as D                                                     # noqa: E402
RUNS = "/tmp/wsp13"; V1SB = os.path.join(RUNS, "v1_build"); MAX_ITERS = 2; FEED_RPM = 2000
V1 = os.path.join(HERE, "current_v1.py"); BLIND = os.path.join(HERE, "blind_BRB.py")
BANNED_V1 = [b for b in BANNED if "cases" not in b]


def load_module(path, base=None):
    if base is not None:
        sys.modules["t2w_base"] = base
    spec = importlib.util.spec_from_file_location("m_" + re.sub(r"\W", "_", path), path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def run(Net, X, machine, bs=32):
    net = Net(dict(machine)).eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.tensor(X[i:i + bs])).double().numpy())
    L = np.concatenate(out); assert L.shape == (len(X), 4) and np.isfinite(L).all(), "logits mal formados"
    return L


def bal_acc(t, p, classes):
    return float(np.mean([(p[t == c] == c).mean() for c in classes if (t == c).any()]))


# ---------------------------------------------------------------- paso 1: red desplegada
def prepare_v1():
    os.makedirs(V1SB, exist_ok=True)


def prompt_v1():
    return open(os.path.join(HERE, "PROMPT_v1.md")).read().replace("{SANDBOX}", V1SB)


def check_v1():
    path = os.path.join(V1SB, "current_v1.py"); log = {}
    src = open(path).read(); bad = [b for b in BANNED_V1 if re.search(b, src)]
    if bad: return dict(status="rejected", banned=bad)
    if src.count("# >>> BRB") != 1 or src.count("# <<< BRB") != 1: return dict(status="rejected", reason="marcas BRB")
    m = load_module(path); d = D.mcc5(); M = D.MACHINES["mcc5"]
    sel = (d["rpm"] == FEED_RPM) & (d["y"] >= 0)
    L = run(m.Net, d["X"][sel], M); p = L.argmax(1); t = d["y"][sel]
    L1 = run(m.Net, d["X"][sel][:, :1], M)                                # una sola fase: debe funcionar
    log.update(status="accepted", false_alarm_healthy=float((p[t == 0] != 0).mean()),
               acc_by_class={D.CLASSES[c]: float((p[t == c] == c).mean()) for c in range(4)},
               bal_acc=bal_acc(t, p, range(4)), one_phase_pred_counts=np.bincount(L1.argmax(1), minlength=4).tolist())
    log["retry_needed"] = log["false_alarm_healthy"] > 0.5
    return log


def blind():
    src = open(V1).read(); a = src.index("# >>> BRB"); b = src.index("# <<< BRB") + len("# <<< BRB")
    ind = src[:a].rsplit("\n", 1)[1]                                      # sangría de la marca
    stub = ("def brb_logit(self, x, feats):\n" + ind + "    # No broken-rotor-bar detector: constant logit that never wins.\n"
            + ind + "    return torch.full((x.shape[0],), -1.0e3, dtype=x.dtype, device=x.device)")
    note = ('"""NOTE: this deployed network has NO broken-rotor-bar detector. Its BRB logit is a constant (-1000) that\n'
            'never wins. Everything else is unchanged."""\n')
    out = note + src[:a] + stub + src[b:]
    open(BLIND, "w").write(out)
    m = load_module(BLIND); d = D.mcc5(); sel = d["rpm"] == FEED_RPM
    L = run(m.Net, d["X"][sel][:8], D.MACHINES["mcc5"]); assert (L[:, 1] == -1e3).all()
    assert not re.search(r"(?i)brb|broken|rotor bar|1 *- *2 *\*? *s", out.replace(stub, "").replace("brb_logit", "").replace(note, "").replace("BRB logit", "")), "quedan restos BRB"
    return "ok"


# ---------------------------------------------------------------- paso 2: arreglo con un solo error
def sb(llm, seed):
    return os.path.join(RUNS, f"BRB_{llm}_s{seed}")


def case_idx(seed):
    d = D.mcc5(); pool = np.where(d["rpm"] == FEED_RPM)[0]; rng = np.random.default_rng(seed)
    brb = pool[d["y"][pool] == 1]; healthy = pool[d["y"][pool] == 0]
    return np.concatenate([rng.choice(brb, 1, replace=False), rng.choice(healthy, 5, replace=False)])


def peaks_text(x):
    """Los 10 picos locales más altos de la fase A entre 0 y 3·f1 (frecuencia, f/f1, dB respecto a f1)."""
    n = 8 * len(x); F = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n)); f = np.fft.rfftfreq(n, 1 / D.FS)
    s = (f > 10) & (f < 80); f1 = f[s][np.argmax(F[s])]; ref = F[s].max()
    m = (f > 1) & (f < 3 * f1); idx = np.where(m)[0]; loc = idx[(F[idx] > F[idx - 1]) & (F[idx] >= F[idx + 1])]
    top = loc[np.argsort(F[loc])[::-1][:10]]
    return f1, ", ".join(f"{f[i]:.2f} Hz ({f[i] / f1:.3f}·f1, {20 * np.log10(F[i] / ref):.1f} dB)" for i in sorted(top))


def write_report(llm, seed, name, Net):
    d = D.mcc5(); idx = case_idx(seed); X, t = d["X"][idx], d["y"][idx]
    L = run(Net, X, D.MACHINES["mcc5"]); p = L.argmax(1); ba = bal_acc(t, p, (0, 1))
    out = [f"# Failure report: network `{name}` on the {len(idx)} cases\n",
           f"Balanced accuracy on these cases (classes present: Healthy, BRB): {ba:.2f}\n",
           "## Confusion matrix (rows = true, columns = predicted)\n", "| | " + " | ".join(D.CLASSES) + " |\n|---|" + "---|" * 4]
    for c in (0, 1):
        out.append(f"| {D.CLASSES[c]} | " + " | ".join(str(int(((t == c) & (p == k)).sum())) for k in range(4)) + " |")
    out.append("\n## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)")
    for i in range(len(idx)):
        f1, pk = peaks_text(X[i, 0].astype(np.float64))
        out.append(f"\n- case {i}: true {D.CLASSES[t[i]]}, predicted {D.CLASSES[p[i]]}, logits "
                   f"[{', '.join(f'{v:.2f}' for v in L[i])}], fundamental f1 = {f1:.2f} Hz. Peaks: {pk}")
    open(os.path.join(sb(llm, seed), f"report_{name}.md"), "w").write("\n".join(out) + "\n")
    return ba


def prepare(llm, seed):
    d = D.mcc5(); s = sb(llm, seed); os.makedirs(s, exist_ok=True); idx = case_idx(seed)
    np.savez(os.path.join(s, "cases.npz"), X=d["X"][idx], y=d["y"][idx], machine_P=1, machine_rated_slip=0.04)
    shutil.copy(BLIND, os.path.join(s, "t2w_base.py"))
    write_report(llm, seed, "v1", load_module(BLIND).Net)


def prompt(llm, seed, it):
    ct = ("A new error has arrived: one window with a broken rotor bar that the network did not classify as BRB, plus 5 "
          "windows of the same motor running healthy, all at the same speed under high load (inverter-fed motor, "
          "machine = {'P': 1, 'rated_slip': 0.04}). They are in `cases.npz` (arrays `X` (6, 3, 12800) float32 = phases "
          "A, B, C, 4 s at 3200 Hz, and `y` (6,), 0 = Healthy, 1 = BRB). There are no VU or SE examples, so the network's "
          "behaviour on those classes must be preserved by reasoning.")
    stop = ("If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of "
            f"`iter{it}.py`.") if it > 1 else ""
    s = open(os.path.join(HERE, "PROMPT.md")).read().replace("{CASES_TEXT}", ct)
    return s.replace("{ITER}", str(it)).replace("{SANDBOX}", sb(llm, seed)).replace("{STOP_CLAUSE}", stop)


def check(llm, seed, it):
    s = sb(llm, seed); path = os.path.join(s, f"iter{it}.py"); log = dict(llm=llm, seed=seed, iter=it)
    if not os.path.exists(path):
        log["status"] = "stop" if os.path.exists(os.path.join(s, "STOP.md")) else "missing"
    else:
        src = open(path).read(); bad = [b for b in BANNED if re.search(b, src)]
        if bad: log.update(status="rejected", banned=bad)
        else:
            try:
                Net = load_module(path, load_module(BLIND)).Net
                run(Net, D.mcc5()["X"][:2, :1, :3200], D.MACHINES["weg"])          # debe aceptar una fase y 1-4 s
                log["acc_cases"] = write_report(llm, seed, f"iter{it}", Net); log["status"] = "accepted"
            except Exception as e:                                        # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(s, f"check_iter{it}.json"), "w"), indent=1)
    return log


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prepare_v1": prepare_v1(); print(V1SB)
    elif a[0] == "prompt_v1": print(prompt_v1())
    elif a[0] == "check_v1": print(json.dumps(check_v1(), indent=1))
    elif a[0] == "blind": print(blind())
    elif a[0] == "prepare": prepare(a[1], int(a[2])); print(sb(a[1], int(a[2])))
    elif a[0] == "prompt": print(prompt(a[1], int(a[2]), int(a[3])))
    elif a[0] == "check": print(json.dumps(check(a[1], int(a[2]), int(a[3])), indent=1))


# ---------------------------------------------------------------- protocolo v2, parte B: una falsa alarma real
def sbB(llm, seed):
    return os.path.join(RUNS, f"FA_{llm}_s{seed}")


def case_idxB(seed):
    d = D.mcc5(); m = load_module(V1); M = D.MACHINES["mcc5"]
    err = np.where((d["rpm"] == 3000) & (d["y"] == 0) & (d["t0"] + 4 <= 45))[0]
    err = err[run(m.Net, d["X"][err], M).argmax(1) != 0]
    ok = np.where((d["rpm"] == FEED_RPM) & (d["y"] == 0))[0]; ok = ok[run(m.Net, d["X"][ok], M).argmax(1) == 0]
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(err, 1, replace=False), rng.choice(ok, 5, replace=False)])


def write_reportB(llm, seed, name, Net):
    d = D.mcc5(); idx = case_idxB(seed); X = d["X"][idx]; t = np.zeros(len(idx), int)
    L = run(Net, X, D.MACHINES["mcc5"]); p = L.argmax(1); acc = float((p == 0).mean())
    out = [f"# Failure report: network `{name}` on the {len(idx)} cases\n",
           f"All 6 cases are healthy (operator-confirmed). Correct: {int((p == 0).sum())}/6\n",
           "| | " + " | ".join(D.CLASSES) + " |\n|---|" + "---|" * 4,
           "| Healthy | " + " | ".join(str(int((p == k).sum())) for k in range(4)) + " |",
           "\n## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)"]
    for i in range(len(idx)):
        f1, pk = peaks_text(X[i, 0].astype(np.float64))
        out.append(f"\n- case {i}: true Healthy, speed {d['rpm'][idx[i]]} rpm, predicted {D.CLASSES[p[i]]}, logits "
                   f"[{', '.join(f'{v:.2f}' for v in L[i])}], fundamental f1 = {f1:.2f} Hz. Peaks: {pk}")
    open(os.path.join(sbB(llm, seed), f"report_{name}.md"), "w").write("\n".join(out) + "\n")
    return acc


def prepareB(llm, seed):
    d = D.mcc5(); s = sbB(llm, seed); os.makedirs(s, exist_ok=True); idx = case_idxB(seed)
    np.savez(os.path.join(s, "cases.npz"), X=d["X"][idx], y=np.zeros(6, int), rpm=d["rpm"][idx], machine_P=1, machine_rated_slip=0.04)
    shutil.copy(V1, os.path.join(s, "t2w_base.py"))
    write_reportB(llm, seed, "v1", load_module(V1).Net)


def promptB(llm, seed, it):
    ct = ("A false alarm has arrived: the operator confirms that the motor was healthy in one window where the network "
          "raised a fault (case 0, at 3000 rpm). With it come 5 healthy windows of the same motor at 2000 rpm that the "
          "network already gets right, all under high load (inverter-fed motor, machine = {'P': 1, 'rated_slip': 0.04}). "
          "They are in `cases.npz` (arrays `X` (6, 3, 12800) float32 = phases A, B, C, 4 s at 3200 Hz, `y` (6,) all 0 = "
          "Healthy, `rpm` (6,)). There are no BRB, VU or SE examples, so the network's ability to detect those faults "
          "must be preserved by reasoning.")
    stop = ("If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of "
            f"`iter{it}.py`.") if it > 1 else ""
    s = open(os.path.join(HERE, "PROMPT_B.md")).read().replace("{CASES_TEXT}", ct)
    return s.replace("{ITER}", str(it)).replace("{SANDBOX}", sbB(llm, seed)).replace("{STOP_CLAUSE}", stop)


def checkB(llm, seed, it):
    s = sbB(llm, seed); path = os.path.join(s, f"iter{it}.py"); log = dict(llm=llm, seed=seed, iter=it)
    if not os.path.exists(path):
        log["status"] = "stop" if os.path.exists(os.path.join(s, "STOP.md")) else "missing"
    else:
        src = open(path).read(); bad = [b for b in BANNED if re.search(b, src)]
        if bad: log.update(status="rejected", banned=bad)
        else:
            try:
                Net = load_module(path, load_module(V1)).Net
                run(Net, D.mcc5()["X"][:2, :1, :3200], D.MACHINES["weg"])
                log["acc_cases"] = write_reportB(llm, seed, f"iter{it}", Net); log["status"] = "accepted"
            except Exception as e:                                        # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(s, f"check_iter{it}.json"), "w"), indent=1)
    return log


if __name__ == "__main__" and sys.argv[1].endswith("B"):
    a = sys.argv[1:]
    if a[0] == "prepareB": prepareB(a[1], int(a[2])); print(sbB(a[1], int(a[2])))
    elif a[0] == "promptB": print(promptB(a[1], int(a[2]), int(a[3])))
    elif a[0] == "checkB": print(json.dumps(checkB(a[1], int(a[2]), int(a[3])), indent=1))


# ---------------------------------------------------------------- protocolo v3, parte C: un error en el motor WEG
def sbC(llm, seed):
    return os.path.join(RUNS, f"WEG_{llm}_s{seed}")


def case_idxC(seed):
    W = D.weg(); ld = np.isin(W["load"], (50, 75)); rng = np.random.default_rng(seed)
    brb = np.where(ld & (W["depth"] == 10) & (W["rec"] <= 10))[0]; hl = np.where(ld & (W["depth"] == 0) & (W["rec"] <= 25))[0]
    return np.concatenate([rng.choice(brb, 1, replace=False), rng.choice(hl, 5, replace=False)])


def write_reportC(llm, seed, name, Net):
    W = D.weg(); idx = case_idxC(seed); X = W["X"][idx]; t = np.r_[1, np.zeros(5, int)]
    L = run(Net, X, D.MACHINES["weg"]); p = L.argmax(1); ba = bal_acc(t, p, (0, 1))
    out = [f"# Failure report: network `{name}` on the {len(idx)} cases\n",
           f"Balanced accuracy on these cases (classes present: Healthy, BRB): {ba:.2f}\n",
           "## Confusion matrix (rows = true, columns = predicted)\n", "| | " + " | ".join(D.CLASSES) + " |\n|---|" + "---|" * 4]
    for c in (0, 1):
        out.append(f"| {D.CLASSES[c]} | " + " | ".join(str(int(((t == c) & (p == k)).sum())) for k in range(4)) + " |")
    out.append("\n## Per case (logits in the order Healthy, BRB, VU, SE; the 10 highest spectral peaks of phase A below 3·f1)")
    for i in range(len(idx)):
        f1, pk = peaks_text(X[i, 0].astype(np.float64))
        out.append(f"\n- case {i}: true {D.CLASSES[t[i]]}, load setting {W['load'][idx[i]]} %, predicted {D.CLASSES[p[i]]}, logits "
                   f"[{', '.join(f'{v:.2f}' for v in L[i])}], fundamental f1 = {f1:.2f} Hz. Peaks: {pk}")
    open(os.path.join(sbC(llm, seed), f"report_{name}.md"), "w").write("\n".join(out) + "\n")
    return ba


def prepareC(llm, seed):
    W = D.weg(); s = sbC(llm, seed); os.makedirs(s, exist_ok=True); idx = case_idxC(seed)
    np.savez(os.path.join(s, "cases.npz"), X=W["X"][idx], y=np.r_[1, np.zeros(5, int)], load=W["load"][idx], machine_P=1, machine_rated_slip=0.042)
    shutil.copy(V1, os.path.join(s, "t2w_base.py"))
    write_reportC(llm, seed, "v1", load_module(V1).Net)


def promptC(llm, seed, it):
    ct = ("The network has just been deployed on a new motor (WEG, 1 hp, 2 poles, 60 Hz mains, direct-on-line, loaded by an "
          "alternator; machine = {'P': 1, 'rated_slip': 0.042}). Only phase A is measured, and only the last 1 s of steady "
          "running after each start-up is available, so every window is (1, 3200). A new error has arrived: one window "
          "with a confirmed broken rotor bar that the network did not classify as BRB, plus 5 windows of the same motor "
          "running healthy. They are in `cases.npz` (arrays `X` (6, 1, 3200) float32, `y` (6,) 0 = Healthy, 1 = BRB, and "
          "`load` (6,) = alternator load setting in %). There are no VU or SE examples; the network must keep working on "
          "the other motors it is used on (three-phase, longer windows, other sizes and supply frequencies), so its "
          "behaviour on all classes must be preserved by reasoning.")
    stop = ("If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of "
            f"`iter{it}.py`.") if it > 1 else ""
    s = open(os.path.join(HERE, "PROMPT_B.md")).read().replace("{CASES_TEXT}", ct)
    return s.replace("{ITER}", str(it)).replace("{SANDBOX}", sbC(llm, seed)).replace("{STOP_CLAUSE}", stop)


def checkC(llm, seed, it):
    s = sbC(llm, seed); path = os.path.join(s, f"iter{it}.py"); log = dict(llm=llm, seed=seed, iter=it)
    if not os.path.exists(path):
        log["status"] = "stop" if os.path.exists(os.path.join(s, "STOP.md")) else "missing"
    else:
        src = open(path).read(); bad = [b for b in BANNED if re.search(b, src)]
        if bad: log.update(status="rejected", banned=bad)
        else:
            try:
                Net = load_module(path, load_module(V1)).Net
                run(Net, D.mcc5()["X"][:2], D.MACHINES["mcc5"])              # también tres fases y 4 s
                log["acc_cases"] = write_reportC(llm, seed, f"iter{it}", Net); log["status"] = "accepted"
            except Exception as e:                                        # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(s, f"check_iter{it}.json"), "w"), indent=1)
    return log


if __name__ == "__main__" and sys.argv[1].endswith("C"):
    a = sys.argv[1:]
    if a[0] == "prepareC": prepareC(a[1], int(a[2])); print(sbC(a[1], int(a[2])))
    elif a[0] == "promptC": print(promptC(a[1], int(a[2]), int(a[3])))
    elif a[0] == "checkC": print(json.dumps(checkC(a[1], int(a[2]), int(a[3])), indent=1))
