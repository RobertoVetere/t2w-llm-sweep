"""Harness of experiment 16 (see PROTOCOL.md): the inner-race task of experiment 11 with nothing announced.
Sandboxes live OUTSIDE the repository (/tmp/wsp16) and are copied into runs/ when the agents finish.

  python harness16.py prepare COND SEED        COND in {C1, C0}: C1 = one missed IR window + 5 healthy; C0 = 5 healthy only
  python harness16.py prompt  COND SEED IT
  python harness16.py check   COND SEED IT
  python harness16.py status
"""
import os, sys, re, json, shutil, importlib.util, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "06_automated_loop")]
import harness as H                                                   # noqa: E402
from harness import dataset, bal_acc, CLASSES, FGRID, BANDS, env_spectra, BANNED  # noqa: E402
import silent_v0                                                      # noqa: E402
RUNS = os.environ.get("T2W_RUNS16", "/tmp/wsp16"); MAX_ITERS = 2; FEEDBACK_RPM = (1730, 1750)
IR = 1
SRC = os.path.join(HERE, "silent_v0.py")
SEEDS = {"C1": range(161, 171), "C0": range(181, 191)}

# Nothing here says which detector is missing (experiment 11 said so in the prompt, in the code and in a constant logit).
V1_TEXT = "It has been in service for some months and has never raised a false alarm."
CASES_TEXT = {
    "C1": ("A new error has arrived from the field: one window that v1 classified as Normal, although the workshop later "
           "found an inner-race fault in that bearing, plus 5 windows of the same machine running healthy. They are in "
           "`cases.npz` (arrays `X` (6, 24000) float32, `y` (6,) with the true class index, `rpm` (6,)). There are no "
           "examples of the other fault classes, so v1's behaviour on them must be preserved by reasoning."),
    "C0": ("A new error has arrived from the field: the workshop found an inner-race fault in a bearing that v1 had "
           "classified as Normal; the vibration recording of that event was not kept. You have 5 windows of the same "
           "machine running healthy in `cases.npz` (arrays `X` (5, 24000) float32, `y` (5,) with the true class index, "
           "`rpm` (5,)). There are no fault examples, so v1's behaviour on the other fault classes must be preserved by "
           "reasoning."),
}


def sb(cond, seed):
    return os.path.join(RUNS, f"{cond}_s{seed}")


def case_idx(cond, seed):
    X, y, rpm, _, _ = dataset()
    pool = np.where(np.isin(rpm, FEEDBACK_RPM))[0]
    p, _ = H.run(silent_v0.HandNet, X[pool], rpm[pool]); rng = np.random.default_rng(seed)
    missed = pool[(y[pool] == IR) & (p != IR)]; healthy = pool[y[pool] == 0]
    h = rng.choice(healthy, 5, replace=False)
    return np.concatenate([rng.choice(missed, 1, replace=False), h]) if cond == "C1" else h


def load_net(path):
    sys.modules["t2w_base"] = silent_v0
    spec = importlib.util.spec_from_file_location("agent_" + re.sub(r"\W", "_", path), path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.Net


def write_report(cond, seed, name, make):
    """Same report as experiment 11; it lists every class and every fault order alike, so it names no missing detector."""
    X, y, rpm, size, _ = dataset(); idx = case_idx(cond, seed)
    Xf, t, rf, sf = X[idx], y[idx], rpm[idx], size[idx]
    p, lg = H.run(make, Xf, rf); o = silent_v0.fault_orders(); ORD = H.ORD
    marks = {"BPFO": o["bpfo"], "2xBPFO": 2 * o["bpfo"], "BPFI": o["bpfi"], "BSF": o["bsf"], "2xBSF": 2 * o["bsf"],
             "FTF": o["ftf"], "1x shaft": 1.0, "2x shaft": 2.0}
    present = sorted(set(t.tolist()))
    out = [f"# Failure report: network `{name}` on the {len(idx)} cases\n",
           f"Balanced accuracy on these cases (classes present: {', '.join(CLASSES[c] for c in present)}): {bal_acc(t, p):.2f}\n",
           "## Confusion matrix (rows = true, columns = predicted)\n", "| | " + " | ".join(CLASSES) + " |\n|---|" + "---|" * 4]
    for cc in present:
        out.append(f"| {CLASSES[cc]} | " + " | ".join(str(int(((t == cc) & (p == d)).sum())) for d in range(4)) + " |")
    out.append("\nReference orders (multiples of shaft speed): " + ", ".join(f"{a}={v:.3f}" for a, v in marks.items()) + "\n")
    Z = env_spectra(Xf)
    for cc in present:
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
    open(os.path.join(sb(cond, seed), f"report_{name}.md"), "w").write("\n".join(out))
    return bal_acc(t, p)


def prepare(cond, seed):
    d = sb(cond, seed); os.makedirs(d, exist_ok=True)
    X, y, rpm, _, _ = dataset(); idx = case_idx(cond, seed)
    np.savez(os.path.join(d, "cases.npz"), X=X[idx].astype(np.float32), y=y[idx], rpm=rpm[idx])
    shutil.copy(SRC, os.path.join(d, "t2w_base.py"))
    print(f"{cond}_s{seed}: ready, deployed v0 on the cases = {write_report(cond, seed, 'v1', silent_v0.HandNet):.2f}")


def prompt(cond, seed, it):
    s = open(os.path.join(HERE, "PROMPT.md")).read().replace("{CASES_TEXT}", CASES_TEXT[cond]).replace("{V1_TEXT}", V1_TEXT)
    stop = ("If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of "
            f"`iter{it}.py`.") if it > 1 else ""
    return s.replace("{ITER}", str(it)).replace("{SANDBOX}", sb(cond, seed)).replace("{STOP_CLAUSE}", stop)


def check(cond, seed, it):
    d = sb(cond, seed); path = os.path.join(d, f"iter{it}.py"); log = {"cond": cond, "seed": seed, "iter": it}
    if not os.path.exists(path):
        log["status"] = "stop" if os.path.exists(os.path.join(d, "STOP.md")) else "missing"
    else:
        src = open(path).read(); bad = [b for b in BANNED if re.search(b, src)]
        if bad: log.update(status="rejected", banned=bad)
        elif "fault_orders" not in src: log.update(status="rejected", reason="does not use t2w_base.fault_orders()")
        else:
            try:
                log["acc_cases"] = write_report(cond, seed, f"iter{it}", load_net(path)); log["status"] = "accepted"
            except Exception as e:                                   # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(d, f"check_iter{it}.json"), "w"), indent=1); print(json.dumps(log)); return log


def final_net_path(cond, seed, root=RUNS):
    d = os.path.join(root, f"{cond}_s{seed}"); last = None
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
        cond, seed = sys.argv[2], int(sys.argv[3])
        if c == "prepare": prepare(cond, seed)
        elif c == "prompt": print(prompt(cond, seed, int(sys.argv[4])))
        elif c == "check": check(cond, seed, int(sys.argv[4]))
