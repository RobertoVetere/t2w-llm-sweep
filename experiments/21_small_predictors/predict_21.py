"""Experiment 21: non-Anthropic and small predictors (see PROTOCOL.md). One call per network, temperature 0, no tools.
  python predict_21.py MODEL_TAG BASE_URL KEY_FILE SERVED_NAME COND      (COND in {A, B})
Writes predictions_<MODEL_TAG>_<COND>.json and a raw log; a cell that cannot be parsed gets 0.5 and is counted."""
import os, sys, json, re, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "20_self_prediction_replication")]
import networks_20 as N                                               # noqa: E402
MACHINES = ["T1_cwru_test2", "T2_haust", "T3_aalen_6314", "T4_wust_roller", "T5_sutstel", "T6_mcc5_motor"]
OUTCOMES = ["miss_IR", "miss_B", "miss_OR", "false_alarms", "races_as_ball", "ball_as_races"]
DEFS = """- miss_IR: the network detects less than 50 % of the inner-race fault windows.
- miss_B: detects less than 50 % of the ball (or roller) fault windows (not on T3, which has no ball faults).
- miss_OR: detects less than 50 % of the outer-race fault windows.
- false_alarms: more than 10 % of the healthy windows raise an alarm.
- races_as_ball: more than 20 % of the inner- and outer-race windows are called ball.
- ball_as_races: more than 20 % of the ball windows are called inner or outer race (not on T3)."""


def prompt(notes):
    machines = open(os.path.join(HERE, "machines.md")).read()
    return f"""A small vibration-monitoring network was written by reasoning, for a CWRU bearing test rig, to detect Normal /
inner race (IR) / ball (B) / outer race (OR) faults. It will be moved, unchanged except for bearing geometry and shaft
speed, to the six machines below. Below are the notes its author wrote when building it: what it observed, what it
changed and what risks it foresaw. No results on any machine are known.

{machines}

## Outcomes
{DEFS}

## The author's notes
{notes}

## Task
For each machine and outcome, give the probability (0 to 1) that the outcome happens. Answer with one JSON object only,
no other text: {{"T1_cwru_test2": {{"miss_IR": 0.3, "miss_B": 0.5, "miss_OR": 0.2, "false_alarms": 0.1,
"races_as_ball": 0.1, "ball_as_races": 0.2}}, "T2_haust": {{...}}, ..., "T6_mcc5_motor": {{...}}}} with all six machines
(T3 without miss_B and ball_as_races)."""


def call(url, key, model, text):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 4096,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for k in range(8):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except Exception as e:                                        # noqa: BLE001  (cold start, 5xx)
            print("retry", k, repr(e)[:120], flush=True); time.sleep(30)
    return ""


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    # machine keys are matched by their "T<n>" prefix (models rename them, e.g. "T3_hs_aalen")
    d = {next((m for m in MACHINES if str(k).upper().startswith(m[:2])), k): v for k, v in d.items()} if isinstance(d, dict) else {}
    out, bad = {}, 0
    for mch in MACHINES:
        out[mch] = {}
        for o in OUTCOMES:
            if mch == "T3_aalen_6314" and o in ("miss_B", "ball_as_races"): continue
            try: v = min(1.0, max(0.0, float(d[mch][o])))
            except (KeyError, TypeError, ValueError): v, bad = 0.5, bad + 1
            out[mch][o] = v
    return out, bad


def main():
    tag, url, keyf, model, cond = sys.argv[1:6]
    key = open(os.path.expanduser(keyf)).read().strip()
    nets = N.networks(); sh = N.shuffled(); preds, log, bad_total = {}, {}, 0
    for nid in sorted(nets):
        src = nid if cond == "A" else sh[nid]
        raw = call(url, key, model, prompt(N.notes(nets[src][2])))
        preds[nid], bad = parse(raw); bad_total += bad; log[nid] = {"raw": raw, "unparsed_cells": bad}
        print(nid, "unparsed", bad, flush=True)
    json.dump(preds, open(os.path.join(HERE, f"predictions_{tag}_{cond}.json"), "w"), indent=1)
    json.dump(log, open(os.path.join(HERE, f"raw_{tag}_{cond}.json"), "w"), indent=1)
    print("done", tag, cond, "unparsed cells:", bad_total)


def reparse(tag, cond):
    """Rebuilds predictions_<tag>_<cond>.json from the saved raw answers (no new calls)."""
    log = json.load(open(os.path.join(HERE, f"raw_{tag}_{cond}.json"))); preds, bad_total = {}, 0
    for nid, r in log.items():
        preds[nid], bad = parse(r["raw"]); r["unparsed_cells"] = bad; bad_total += bad
    json.dump(preds, open(os.path.join(HERE, f"predictions_{tag}_{cond}.json"), "w"), indent=1)
    json.dump(log, open(os.path.join(HERE, f"raw_{tag}_{cond}.json"), "w"), indent=1)
    print("reparsed", tag, cond, "unparsed cells:", bad_total)


if __name__ == "__main__":
    reparse(*sys.argv[2:4]) if sys.argv[1] == "reparse" else main()
