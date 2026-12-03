"""Arnés del exp. 15 (ver PROTOCOL.md). Sandboxes en /tmp/wsp15.
  python harness15.py prepare TASK LLM SEED | prompt TASK LLM SEED IT | check TASK LLM SEED IT     TASK en {OR, IR, B}"""
import os, sys, re, json, shutil, importlib.util, numpy as np, torch
from scipy.signal import butter, sosfiltfilt, hilbert
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "06_automated_loop")]
from harness import BANNED                                             # noqa: E402
import data15 as D                                                     # noqa: E402
RUNS = "/tmp/wsp15"; BASE = os.path.join(HERE, "deployed_v1.py"); CLS = {"IR": 1, "B": 2, "OR": 3}
NAMES = ["Normal", "IR", "B", "OR"]; WORD = {"IR": "inner-race", "B": "rolling-element (roller)", "OR": "outer-race"}


def load_module(path, base=None):
    if base is not None: sys.modules["t2w_base"] = base
    spec = importlib.util.spec_from_file_location("m_" + re.sub(r"\W", "_", path), path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def set_geom(mods, g):
    for m in mods: m.NB, m.DBALL, m.DPITCH, m.ANG = g


def run(Net, X, rpm, bs=8):
    out = np.zeros((len(X), 4))
    with torch.no_grad():
        for r in np.unique(rpm):
            net = Net(int(r)).eval(); j = np.where(rpm == r)[0]
            for i in range(0, len(j), bs): out[j[i:i + bs]] = net(torch.tensor(X[j[i:i + bs]])).double().numpy()
    assert np.isfinite(out).all(); return out


def bal(y, p, classes):
    return float(np.mean([(p[y == c] == c).mean() for c in classes if (y == c).any()]))


def sb(task, llm, seed): return os.path.join(RUNS, f"{task}_{llm}_s{seed}")


def case_idx(task, seed):
    d = D.citef(); pool = np.where(D.pool_mask(d))[0]; rng = np.random.default_rng(seed)
    return np.r_[rng.choice(pool[d["y"][pool] == CLS[task]], 1), rng.choice(pool[d["y"][pool] == 0], 5, replace=False)]


def env_peaks(x, rpm, base):
    sos = butter(4, (2000, 15000), "bandpass", fs=48000, output="sos")
    e = np.abs(hilbert(sosfiltfilt(sos, x.astype(np.float64)))); e -= e.mean()
    S = np.abs(np.fft.rfft(e * np.hanning(len(e)))); f = np.fft.rfftfreq(len(e), 1 / 48000); fr = rpm / 60
    m = (f > 0.2 * fr) & (f < 12 * fr); idx = np.where(m)[0]; med = np.median(S[idx])
    loc = idx[(S[idx] > S[idx - 1]) & (S[idx] >= S[idx + 1])]; top = loc[np.argsort(S[loc])[::-1][:10]]
    return ", ".join(f"{f[i]:.2f} Hz ({f[i] / fr:.3f}x shaft, {S[i] / med:.1f}x median)" for i in sorted(top))


def write_report(task, llm, seed, name, Net, base):
    d = D.citef(); idx = case_idx(task, seed); X, y, rpm = d["X"][idx], d["y"][idx], d["rpm"][idx]
    L = run(Net, X, rpm); p = L.argmax(1); c = CLS[task]; o = base.fault_orders()
    out = [f"# Failure report: network `{name}` on the {len(idx)} cases\n",
           f"Balanced accuracy on these cases (classes present: Normal, {NAMES[c]}): {bal(y, p, (0, c)):.2f}\n",
           "## Confusion matrix (rows = true, columns = predicted)\n", "| | " + " | ".join(NAMES) + " |\n|---|" + "---|" * 4]
    for cc in (0, c):
        out.append(f"| {NAMES[cc]} | " + " | ".join(str(int(((y == cc) & (p == k)).sum())) for k in range(4)) + " |")
    out.append("\nReference orders (multiples of shaft speed): " + ", ".join(
        f"{k}={v:.4f}" for k, v in [("BPFO", o["bpfo"]), ("BPFI", o["bpfi"]), ("BSF", o["bsf"]), ("2xBSF", 2 * o["bsf"]), ("FTF", o["ftf"]), ("1x shaft", 1.0)]))
    out.append("\n## Per case (logits Normal, IR, B, OR; the 10 highest peaks of the envelope spectrum, band 2-15 kHz, 0.2-12 orders)")
    for i in range(len(idx)):
        out.append(f"\n- case {i}: true {NAMES[y[i]]}, {rpm[i]} rpm, predicted {NAMES[p[i]]}, logits [{', '.join(f'{v:.2f}' for v in L[i])}]. "
                   f"Envelope peaks: {env_peaks(X[i, 0], rpm[i], base)}")
    open(os.path.join(sb(task, llm, seed), f"report_{name}.md"), "w").write("\n".join(out) + "\n"); return bal(y, p, (0, c))


def prepare(task, llm, seed):
    d = D.citef(); s = sb(task, llm, seed); os.makedirs(s, exist_ok=True); idx = case_idx(task, seed)
    np.savez(os.path.join(s, "cases.npz"), X=d["X"][idx], y=d["y"][idx], rpm=d["rpm"][idx])
    shutil.copy(BASE, os.path.join(s, "t2w_base.py")); base = load_module(BASE)
    write_report(task, llm, seed, "v1", base.Net, base)


def prompt(task, llm, seed, it):
    others = {"IR": "rolling-element or outer-race", "OR": "inner-race or rolling-element", "B": "inner- or outer-race"}[task]
    ct = (f"A new error has arrived from the depot: case 0 is a window with a confirmed {WORD[task]} fault (found at "
          f"inspection) that the deployed network classified as Normal. With it come 5 windows of the same axlebox running "
          f"healthy. They are in `cases.npz` (arrays `X` (6, 1, 192000) float32, `y` (6,) with 0 = Normal, 1 = IR, 2 = B, "
          f"3 = OR, and `rpm` (6,)). There are no {others} examples, so the network's behaviour on those classes must be "
          "preserved (or improved) by reasoning.")
    stop = ("If you find no further change with a physical explanation, write `STOP.md` explaining why, instead of "
            f"`iter{it}.py`.") if it > 1 else ""
    s = open(os.path.join(HERE, "PROMPT.md")).read().replace("{CASES_TEXT}", ct)
    return s.replace("{ITER}", str(it)).replace("{SANDBOX}", sb(task, llm, seed)).replace("{STOP_CLAUSE}", stop)


def check(task, llm, seed, it):
    s = sb(task, llm, seed); path = os.path.join(s, f"iter{it}.py"); log = dict(task=task, llm=llm, seed=seed, iter=it)
    if not os.path.exists(path):
        log["status"] = "stop" if os.path.exists(os.path.join(s, "STOP.md")) else "missing"
    else:
        src = open(path).read(); bad = [b for b in BANNED if re.search(b, src)]
        if bad: log.update(status="rejected", banned=bad)
        elif "fault_orders" not in src: log.update(status="rejected", reason="no usa t2w_base.fault_orders()")
        else:
            try:
                base = load_module(BASE); Net = load_module(path, base).Net
                log["acc_cases"] = write_report(task, llm, seed, f"iter{it}", Net, base); log["status"] = "accepted"
            except Exception as e:                                        # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(s, f"check_iter{it}.json"), "w"), indent=1); return log


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prepare": prepare(a[1], a[2], int(a[3])); print(sb(a[1], a[2], int(a[3])))
    elif a[0] == "prompt": print(prompt(a[1], a[2], int(a[3]), int(a[4])))
    elif a[0] == "check": print(json.dumps(check(a[1], a[2], int(a[3]), int(a[4])), indent=1))
