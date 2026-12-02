"""Arnés del exp. 11 (ver PROTOCOL.md): el del exp. 10 generalizado a otra clase nueva (IR u OR) y a otro LLM.
Los sandboxes viven FUERA del repositorio (/tmp/wsp11) y se copian al repositorio al terminar.

  python harness11.py prepare TASK LLM SEED      TASK en {IR, OR, B}; LLM en {opus, sonnet}
  python harness11.py prompt  TASK LLM SEED IT
  python harness11.py check   TASK LLM SEED IT
  python harness11.py status
"""
import os, sys, re, json, shutil, importlib, importlib.util, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "06_automated_loop")]
import harness as H                                                   # noqa: E402
from harness import handnet, dataset, bal_acc, CLASSES, FGRID, BANDS, env_spectra, BANNED, E1  # noqa: E402
import blind_IR, blind_OR                                             # noqa: E402
RUNS = "/tmp/wsp11"; MAX_ITERS = 2; FEEDBACK_RPM = (1730, 1750)
CLS = {"IR": 1, "B": 2, "OR": 3}
MOD = {"IR": blind_IR, "OR": blind_OR, "B": handnet}
SRC = {"IR": os.path.join(HERE, "blind_IR.py"), "OR": os.path.join(HERE, "blind_OR.py"), "B": os.path.join(E1, "handnet.py")}
NAME = {"IR": "inner-race", "B": "ball", "OR": "outer-race"}
V1_TEXT = {"B": "It never raises false alarms but detects almost no ball faults.",
           "IR": "It never raises false alarms, but it has no inner-race detector: its IR logit is a constant that never wins (see the note at the top of `t2w_base.py`).",
           "OR": "It never raises false alarms, but it has no outer-race detector: its OR logit is a constant that never wins (see the note at the top of `t2w_base.py`)."}


def sb(task, llm, seed):
    return os.path.join(RUNS, f"{task}_{llm}_s{seed}")


def case_idx(task, seed):
    X, y, rpm, _, _ = dataset(); c = CLS[task]
    pool = np.where(np.isin(rpm, FEEDBACK_RPM))[0]
    p, _ = H.run(MOD[task].HandNet, X[pool], rpm[pool]); rng = np.random.default_rng(seed)
    missed = pool[(y[pool] == c) & (p != c)]; healthy = pool[y[pool] == 0]
    return np.concatenate([rng.choice(missed, 1, replace=False), rng.choice(healthy, 5, replace=False)])


def load_net(path, task):
    sys.modules["t2w_base"] = MOD[task]
    spec = importlib.util.spec_from_file_location("agent_" + re.sub(r"\W", "_", path), path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.Net


def write_report(task, llm, seed, name, make):
    X, y, rpm, size, _ = dataset(); idx = case_idx(task, seed); c = CLS[task]
    Xf, t, rf, sf = X[idx], y[idx], rpm[idx], size[idx]
    p, lg = H.run(make, Xf, rf); o = MOD[task].fault_orders(); ORD = H.ORD
    marks = {"BPFO": o["bpfo"], "2xBPFO": 2 * o["bpfo"], "BPFI": o["bpfi"], "BSF": o["bsf"], "2xBSF": 2 * o["bsf"],
             "FTF": o["ftf"], "1x shaft": 1.0, "2x shaft": 2.0}
    out = [f"# Failure report: network `{name}` on the {len(idx)} cases\n",
           f"Balanced accuracy on these cases (classes present: Normal, {CLASSES[c]}): {bal_acc(t, p):.2f}\n",
           "## Confusion matrix (rows = true, columns = predicted)\n", "| | " + " | ".join(CLASSES) + " |\n|---|" + "---|" * 4]
    for cc in (0, c):
        out.append(f"| {CLASSES[cc]} | " + " | ".join(str(int(((t == cc) & (p == d)).sum())) for d in range(4)) + " |")
    out.append("\nReference orders (multiples of shaft speed): " + ", ".join(f"{a}={v:.3f}" for a, v in marks.items()) + "\n")
    Z = env_spectra(Xf)
    for cc in (0, c):
        sel = np.where(t == cc)[0]
        out.append(f"\n## True class: {CLASSES[cc]} ({len(sel)} windows; fault sizes in mils: {sorted(set(sf[sel].tolist()))})")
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
    open(os.path.join(sb(task, llm, seed), f"report_{name}.md"), "w").write("\n".join(out))
    return bal_acc(t, p)


def prepare(task, llm, seed):
    d = sb(task, llm, seed); os.makedirs(d, exist_ok=True)
    X, y, rpm, _, _ = dataset(); idx = case_idx(task, seed)
    np.savez(os.path.join(d, "cases.npz"), X=X[idx].astype(np.float32), y=y[idx], rpm=rpm[idx])
    shutil.copy(SRC[task], os.path.join(d, "t2w_base.py"))
    print(f"{task}_{llm}_s{seed}: listo, v1 desplegada en los casos = {write_report(task, llm, seed, 'v1', MOD[task].HandNet):.2f}")


def prompt(task, llm, seed, it):
    ct = (f"A new error has arrived: one window with an {NAME[task]} fault that v1 did not classify as {CLASSES[CLS[task]]}, "
          if task != "B" else "A new error has arrived: one window with a ball fault that v1 did not classify as ball, ")
    others = {"IR": "ball or outer-race", "OR": "inner-race or ball", "B": "inner- or outer-race"}[task]
    ct += (f"plus 5 windows of the same machine running healthy. They are in `cases.npz` (arrays `X` (6, 24000) float32, "
           f"`y` (6,), `rpm` (6,)); there are no {others} examples, so v1's behaviour on those classes must be preserved by reasoning.")
    s = open(os.path.join(HERE, "PROMPT.md")).read().replace("{CASES_TEXT}", ct).replace("{V1_TEXT}", V1_TEXT[task])
    stop = ("If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of "
            f"`iter{it}.py`.") if it > 1 else ""
    return s.replace("{ITER}", str(it)).replace("{SANDBOX}", sb(task, llm, seed)).replace("{STOP_CLAUSE}", stop)


def check(task, llm, seed, it):
    d = sb(task, llm, seed); path = os.path.join(d, f"iter{it}.py"); log = {"task": task, "llm": llm, "seed": seed, "iter": it}
    if not os.path.exists(path):
        log["status"] = "stop" if os.path.exists(os.path.join(d, "STOP.md")) else "missing"
    else:
        src = open(path).read(); bad = [b for b in BANNED if re.search(b, src)]
        if bad: log.update(status="rejected", banned=bad)
        elif "fault_orders" not in src: log.update(status="rejected", reason="no usa t2w_base.fault_orders()")
        else:
            try:
                log["acc_cases"] = write_report(task, llm, seed, f"iter{it}", load_net(path, task)); log["status"] = "accepted"
            except Exception as e:                                   # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(d, f"check_iter{it}.json"), "w"), indent=1); print(json.dumps(log)); return log


def final_net_path(task, llm, seed, root=RUNS):
    d = os.path.join(root, f"{task}_{llm}_s{seed}"); last = None
    for it in range(1, MAX_ITERS + 1):
        if os.path.exists(os.path.join(d, f"iter{it}.py")) and os.path.exists(os.path.join(d, f"report_iter{it}.md")):
            last = os.path.join(d, f"iter{it}.py")
    return last


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "status":
        for x in sorted(os.listdir(RUNS)):
            print(x, [json.load(open(os.path.join(RUNS, x, f)))["status"] for f in sorted(os.listdir(os.path.join(RUNS, x))) if f.startswith("check")])
    else:
        task, llm, seed = sys.argv[2], sys.argv[3], int(sys.argv[4])
        if c == "prepare": prepare(task, llm, seed)
        elif c == "prompt": print(prompt(task, llm, seed, int(sys.argv[5])))
        elif c == "check": check(task, llm, seed, int(sys.argv[5]))
