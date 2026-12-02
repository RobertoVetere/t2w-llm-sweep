"""Arnés del exp. 10: el del exp. 06 con otros casos (k ventanas de bola falladas por v1 + 5 sanas). Ver PROTOCOL.md.

  python harness10.py prepare K SEED   crea runs/k{K}_s{SEED}
  python harness10.py prompt  K SEED IT
  python harness10.py check   K SEED IT
  python harness10.py status
"""
import os, sys, json, re, shutil, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "06_automated_loop")]
import harness as H                                                   # noqa: E402
from harness import handnet, dataset, bal_acc, CLASSES, FGRID, BANDS, fault_orders, env_spectra, run, load_net, BANNED, E1  # noqa: E402
RUNS = os.path.join(HERE, "runs"); MAX_ITERS = 2
FEEDBACK_RPM = (1730, 1750)


def sb(k, seed):
    return os.path.join(RUNS, f"k{k}_s{seed}")


def v1_pred_pool():
    X, y, rpm, _, _ = dataset()
    pool = np.where(np.isin(rpm, FEEDBACK_RPM))[0]
    p, _ = run(handnet.HandNet, X[pool], rpm[pool])
    return pool, p


def case_idx(k, seed):
    X, y, rpm, _, _ = dataset(); pool, p = v1_pred_pool(); rng = np.random.default_rng(seed)
    missed = pool[(y[pool] == 2) & (p != 2)]; healthy = pool[y[pool] == 0]
    return np.concatenate([rng.choice(missed, k, replace=False), rng.choice(healthy, 5, replace=False)])


def write_report(k, seed, name, make):
    X, y, rpm, size, _ = dataset(); idx = case_idx(k, seed)
    Xf, t, rf, sf = X[idx], y[idx], rpm[idx], size[idx]
    p, lg = run(make, Xf, rf); o = fault_orders(); ORD = H.ORD
    marks = {"BPFO": o["bpfo"], "2xBPFO": 2 * o["bpfo"], "BPFI": o["bpfi"], "BSF": o["bsf"], "2xBSF": 2 * o["bsf"],
             "FTF": o["ftf"], "1x shaft": 1.0, "2x shaft": 2.0}
    out = [f"# Failure report: network `{name}` on the {len(idx)} cases\n",
           f"Balanced accuracy on these cases (classes present: Normal, B): {bal_acc(t, p):.2f}\n",
           "## Confusion matrix (rows = true, columns = predicted)\n", "| | " + " | ".join(CLASSES) + " |\n|---|" + "---|" * 4]
    for c in (0, 2):
        out.append(f"| {CLASSES[c]} | " + " | ".join(str(int(((t == c) & (p == d)).sum())) for d in range(4)) + " |")
    out.append("\nReference orders (multiples of shaft speed): " + ", ".join(f"{a}={v:.3f}" for a, v in marks.items()) + "\n")
    Z = env_spectra(Xf)
    for c in (0, 2):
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
    open(os.path.join(sb(k, seed), f"report_{name}.md"), "w").write("\n".join(out))
    return bal_acc(t, p)


def prepare(k, seed):
    d = sb(k, seed); os.makedirs(d, exist_ok=True)
    X, y, rpm, _, _ = dataset(); idx = case_idx(k, seed)
    np.savez(os.path.join(d, "cases.npz"), X=X[idx].astype(np.float32), y=y[idx], rpm=rpm[idx])
    shutil.copy(os.path.join(E1, "handnet.py"), os.path.join(d, "t2w_base.py"))
    print(f"k{k}_s{seed}: listo, v1 en los casos = {write_report(k, seed, 'v1', handnet.HandNet):.2f}")


def prompt(k, seed, it):
    n = k + 5
    ct = (f"A new error has arrived: {'one window' if k == 1 else f'{k} windows'} with a ball fault that v1 did not classify "
          f"as ball, plus 5 windows of the same machine running healthy. They are in `cases.npz` (arrays `X` ({n}, 24000) "
          f"float32, `y` ({n},), `rpm` ({n},)); there are no inner- or outer-race examples, so v1's behaviour on those "
          f"classes must be preserved by reasoning.")
    s = open(os.path.join(HERE, "PROMPT.md")).read().replace("{CASES_TEXT}", ct)
    stop = ("If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of "
            f"`iter{it}.py`.") if it > 1 else ""
    return s.replace("{ITER}", str(it)).replace("{SANDBOX}", os.path.abspath(sb(k, seed))).replace("{STOP_CLAUSE}", stop)


def check(k, seed, it):
    d = sb(k, seed); path = os.path.join(d, f"iter{it}.py"); log = {"k": k, "seed": seed, "iter": it}
    if not os.path.exists(path):
        log["status"] = "stop" if os.path.exists(os.path.join(d, "STOP.md")) else "missing"
    else:
        src = open(path).read(); bad = [b for b in BANNED if re.search(b, src)]
        if bad: log.update(status="rejected", banned=bad)
        elif "fault_orders" not in src: log.update(status="rejected", reason="no usa t2w_base.fault_orders()")
        else:
            try:
                log["acc_cases"] = write_report(k, seed, f"iter{it}", load_net(path)); log["status"] = "accepted"
            except Exception as e:                                   # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(d, f"check_iter{it}.json"), "w"), indent=1); print(json.dumps(log)); return log


def final_net_path(k, seed):
    d = sb(k, seed); last = None
    for it in range(1, MAX_ITERS + 1):
        if os.path.exists(os.path.join(d, f"iter{it}.py")) and os.path.exists(os.path.join(d, f"report_iter{it}.md")):
            last = os.path.join(d, f"iter{it}.py")
    return last


if __name__ == "__main__":
    c = sys.argv[1]; a = [int(v) for v in sys.argv[2:]]
    if c == "prepare": prepare(*a)
    elif c == "prompt": print(prompt(*a))
    elif c == "check": check(*a)
    elif c == "status":
        for x in sorted(os.listdir(RUNS)):
            k, s = int(x[1:x.index("_")]), int(x.split("_s")[1])
            print(x, [json.load(open(os.path.join(RUNS, x, f)))["status"] for f in sorted(os.listdir(os.path.join(RUNS, x))) if f.startswith("check")], final_net_path(k, s))
