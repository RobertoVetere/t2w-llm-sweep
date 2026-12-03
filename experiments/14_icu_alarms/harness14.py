"""Arnés del exp. 14 (ver PROTOCOL.md). Sandboxes en /tmp/wsp14.
  python harness14.py prepare_v1 | prompt_v1 | check_v1
  python harness14.py prepare LLM SEED | prompt LLM SEED IT | check LLM SEED IT
"""
import os, sys, re, json, shutil, importlib.util, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "06_automated_loop")]
from harness import BANNED                                             # noqa: E402
import data14 as D                                                     # noqa: E402
RUNS = "/tmp/wsp14"; V1SB = os.path.join(RUNS, "v1_build"); V1 = os.path.join(HERE, "icu_v1.py")
BANNED_V1 = [b for b in BANNED if "cases" not in b]; CH = ["ECG primary", "ECG secondary", "PLETH", "ABP"]


def load_module(path, base=None):
    if base is not None: sys.modules["t2w_base"] = base
    spec = importlib.util.spec_from_file_location("m_" + re.sub(r"\W", "_", path), path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def run(Net, X, bs=64):
    net = Net().eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs): out.append(net(torch.tensor(X[i:i + bs])).double().numpy())
    L = np.concatenate(out); assert L.shape == (len(X), 2) and np.isfinite(L).all(), "logits mal formados"; return L


def run_var(Net, X, Ls):
    """Holter: cada segmento con su longitud real, agrupando por longitud."""
    out = np.zeros((len(X), 2)); net = Net().eval()
    with torch.no_grad():
        for l in np.unique(Ls):
            m = np.where(Ls == l)[0]
            for i in range(0, len(m), 64):
                j = m[i:i + 64]; out[j] = net(torch.tensor(X[j][:, :, X.shape[2] - l:])).double().numpy()
    assert np.isfinite(out).all(); return out


def bal(y, p):
    return float(0.5 * ((p[y == 0] == 0).mean() + (p[y == 1] == 1).mean()))


def prepare_v1(): os.makedirs(V1SB, exist_ok=True)


def prompt_v1(): return open(os.path.join(HERE, "PROMPT_v1.md")).read().replace("{SANDBOX}", V1SB)


def check_v1():
    path = os.path.join(V1SB, "icu_v1.py"); src = open(path).read(); bad = [b for b in BANNED_V1 if re.search(b, src)]
    if bad: return dict(status="rejected", banned=bad)
    m = load_module(path); v = D.vtac(); dev = v["split"] == "train"
    p = run(m.Net, v["X"][dev]).argmax(1); y = v["y"][dev]
    run(m.Net, v["X"][:2, :, -1250:])                                    # 5 s también
    Xh = v["X"][:4].copy(); Xh[:, 2:] = 0; run(m.Net, Xh)                 # solo ECG
    b = bal(y, p)
    return dict(status="accepted", dev_bal_acc=b, dev_sens=float((p[y == 1] == 1).mean()),
                dev_false_suppressed=float((p[y == 0] == 0).mean()), retry_needed=b < 0.55)


# ---------------------------------------------------------------- parte B
MODE = os.environ.get("T2W_MODE", "miss")                             # v2: el error es una TV verdadera no confirmada


def sb(llm, seed): return os.path.join(RUNS, f"ICU{'M' if MODE == 'miss' else ''}_{llm}_s{seed}")


def case_idx(seed):
    v = D.vtac(); dev = np.where(v["split"] == "train")[0]; p = run(load_module(V1).Net, v["X"][dev]).argmax(1); y = v["y"][dev]
    rng = np.random.default_rng(seed)
    err = rng.choice(dev[(y == 1) & (p == 0)] if MODE == "miss" else dev[(y == 0) & (p == 1)]); r0 = v["rec"][err]
    okT = dev[(y == 1) & (p == 1) & (v["rec"][dev] != r0)]; okF = dev[(y == 0) & (p == 0) & (v["rec"][dev] != r0)]
    tt = rng.choice(okT, min(2, len(okT)), replace=False); ff = rng.choice(okF, 5 - len(tt), replace=False)
    return np.r_[err, tt, ff]


def write_report(llm, seed, name, Net):
    v = D.vtac(); idx = case_idx(seed); X, y = v["X"][idx], v["y"][idx]; L = run(Net, X); p = L.argmax(1)
    out = [f"# Failure report: network `{name}` on the {len(idx)} cases\n",
           f"Correct: {int((p == y).sum())}/6 (balanced accuracy {bal(y, p):.2f})\n",
           "## Per case (each from a different patient unless noted)"]
    for i in range(len(idx)):
        avail = [CH[c] for c in range(4) if np.abs(X[i, c]).max() > 0]
        stats = "; ".join(f"{CH[c]}: range {X[i, c].min():.2f} to {X[i, c].max():.2f}" for c in range(4) if np.abs(X[i, c]).max() > 0)
        out.append(f"\n- case {i}: expert label {'TRUE VT' if y[i] else 'FALSE alarm'}, network says "
                   f"{'TRUE VT' if p[i] else 'FALSE alarm'}, logits [{L[i, 0]:.2f}, {L[i, 1]:.2f}]. "
                   f"Channels available: {', '.join(avail)}. {stats}")
    open(os.path.join(sb(llm, seed), f"report_{name}.md"), "w").write("\n".join(out) + "\n"); return bal(y, p)


def prepare(llm, seed):
    v = D.vtac(); s = sb(llm, seed); os.makedirs(s, exist_ok=True); idx = case_idx(seed)
    np.savez(os.path.join(s, "cases.npz"), X=v["X"][idx], y=v["y"][idx])
    shutil.copy(V1, os.path.join(s, "t2w_base.py")); write_report(llm, seed, "v1", load_module(V1).Net)


def prompt(llm, seed, it):
    head = ("A new error has arrived: case 0 is a VT alarm that the experts labelled TRUE, but the network did not confirm it."
            if MODE == "miss" else
            "A new error has arrived: case 0 is a VT alarm that the experts labelled FALSE, but the network confirmed it as a true VT.")
    ct = head + (" With it come 5 alarms from other patients that the network already gets right (true VTs and false "
                 "alarms). They are in `cases.npz` (arrays `X` (6, 4, 4000) float32 = the 16 s before each alarm at 250 Hz, "
                 "channels as above, and `y` (6,): 0 = false alarm, 1 = true VT).")
    stop = ("If you find no further change with a physiological explanation, write `STOP.md` explaining why, instead of "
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
                Net = load_module(path, load_module(V1)).Net; v = D.vtac()
                run(Net, v["X"][:2, :, -1250:]); Xh = v["X"][:2].copy(); Xh[:, 2:] = 0; run(Net, Xh)
                log["acc_cases"] = write_report(llm, seed, f"iter{it}", Net); log["status"] = "accepted"
            except Exception as e:                                        # noqa: BLE001
                log.update(status="error", error=repr(e)[:500])
    json.dump(log, open(os.path.join(s, f"check_iter{it}.json"), "w"), indent=1); return log


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prepare_v1": prepare_v1(); print(V1SB)
    elif a[0] == "prompt_v1": print(prompt_v1())
    elif a[0] == "check_v1": print(json.dumps(check_v1(), indent=1))
    elif a[0] == "prepare": prepare(a[1], int(a[2])); print(sb(a[1], int(a[2])))
    elif a[0] == "prompt": print(prompt(a[1], int(a[2]), int(a[3])))
    elif a[0] == "check": print(json.dumps(check(a[1], int(a[2]), int(a[3])), indent=1))
