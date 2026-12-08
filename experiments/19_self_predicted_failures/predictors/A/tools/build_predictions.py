"""Assemble predictions.json from per-network T1 priors, machine shifts and net-specific adjustments."""
import json, math, os

M = ["T1_cwru_test2", "T2_haust", "T3_aalen_6314", "T4_wust_roller", "T5_sutstel", "T6_mcc5_motor"]
K = ["T1", "T2", "T3", "T4", "T5", "T6"]

def lg(p): return math.log(p / (1 - p))
def sg(x): return 1 / (1 + math.exp(-x))

# T1 priors: miss_IR, miss_B, miss_OR, false_alarms, races_as_ball, ball_as_races
BALL = {  # v1 IR/OR kept, B channel changed
    "net_01": (.25, .65, .22, .06, .20, .30),
    "net_02": (.25, .55, .22, .08, .40, .25),
    "net_06": (.25, .60, .22, .06, .35, .28),
    "net_09": (.20, .50, .18, .08, .30, .30),
    "net_11": (.13, .45, .13, .08, .25, .28),
    "net_13": (.15, .40, .15, .10, .35, .30),
    "net_14": (.25, .60, .22, .07, .15, .27),
    "net_20": (.12, .42, .12, .30, .35, .30),
    "net_29": (.25, .55, .22, .05, .40, .27),
    "net_30": (.25, .60, .22, .06, .30, .27),
}
IRW = {  # v1 had only B; IR/OR added, v1 B kept: (miss_IR, miss_OR, FA, BaR)
    "net_03": (.25, .17, .05, .40), "net_04": (.17, .20, .05, .40), "net_05": (.18, .20, .05, .40),
    "net_07": (.28, .17, .05, .40), "net_08": (.20, .12, .05, .45), "net_10": (.18, .17, .05, .40),
    "net_12": (.25, .25, .04, .30), "net_15": (.15, .17, .06, .45), "net_16": (.25, .22, .05, .40),
    "net_17": (.25, .20, .05, .40), "net_18": (.20, .18, .05, .40), "net_19": (.28, .25, .05, .38),
    "net_21": (.25, .22, .05, .40), "net_22": (.20, .20, .05, .40), "net_23": (.12, .12, .07, .45),
    "net_24": (.17, .17, .04, .40), "net_25": (.25, .92, .05, .30), "net_26": (.22, .18, .07, .40),
    "net_27": (.13, .20, .05, .40), "net_28": (.25, .22, .05, .40),
}
base = dict(BALL)
for n, (ir, orr, fa, bar) in IRW.items():
    base[n] = (ir, .85, orr, fa, .10, bar)

SH_RACE = dict(T1=0, T2=.5, T3=1.1, T4=1.9, T5=1.5, T6=1.6)
SH_B = dict(T1=0, T2=.4, T3=0, T4=1.3, T5=1.0, T6=1.1)
FA_BASE = dict(T2=.12, T3=.25, T4=.22, T5=.22, T6=.30)
SH_RAB = dict(T1=0, T2=-.1, T3=.1, T4=.4, T5=.3, T6=.3)
SH_BAR = dict(T1=0, T2=-.3, T3=0, T4=.2, T5=0, T6=0)
SIDEBAND = {"net_03","net_04","net_07","net_08","net_12","net_15","net_16","net_17","net_18","net_19",
            "net_21","net_22","net_23","net_25","net_26","net_28"}
SINGLE_B = {"net_01","net_02","net_06","net_20","net_29"}

def extra(n, k):
    """Net-specific logit adjustments: dict outcome -> shift."""
    e = {}
    add = lambda o, v: e.__setitem__(o, e.get(o, 0) + v)
    if n == "net_08":  # shaft-harmonic exclusion drops every 6314 race line; low speed drops lines on N205
        if k == "T4": add("miss_IR", 1.0); add("miss_OR", 1.0)
        if k == "T5": add("miss_IR", .3); add("miss_OR", .3)
        if k == "T3": add("false_alarms", -.5)
    if n == "net_19":  # construction-time overlap check raises at low rpm on 6314@1000, N205<=600, UC206@600
        if k == "T3": add("miss_IR", 1.3); add("miss_OR", 1.3)
        if k == "T4": [add(o, 1.3) for o in ("miss_IR", "miss_B", "miss_OR")]
        if k == "T5": [add(o, .8) for o in ("miss_IR", "miss_B", "miss_OR")]
    if k == "T3":
        fa = {"net_02": .6, "net_14": .6, "net_29": .5, "net_01": .3, "net_06": .3, "net_20": .3,
              "net_12": .4, "net_15": .3, "net_24": -.2}
        add("false_alarms", fa.get(n, .15 if n in SIDEBAND else 0))
        rab = {"net_02": .6, "net_14": .5, "net_29": .4, "net_01": .3, "net_06": .3, "net_20": .3}
        add("races_as_ball", rab.get(n, 0))
    if n == "net_09":
        if k == "T2": add("false_alarms", 1.0)
        if k in ("T6",): add("false_alarms", .6)
        if k in ("T3", "T4", "T5"): add("false_alarms", .3)
    if n == "net_13":
        if k == "T6": add("false_alarms", .6)
        if k in ("T3", "T5"): add("false_alarms", .3)
        if k in ("T2", "T4"): add("false_alarms", .1)
    if n == "net_11" and k == "T6": add("false_alarms", .4)
    if n == "net_15" and k == "T6": add("false_alarms", .2)
    if n == "net_20":
        if k in ("T4", "T6"): add("false_alarms", .5)
        if k in ("T2", "T5"): add("false_alarms", .2)
    if n in SINGLE_B and k in ("T4", "T5", "T6"): add("races_as_ball", .4)
    if n == "net_14" and k == "T4": add("false_alarms", .4); add("races_as_ball", .5)
    if n in ("net_06", "net_11") and k == "T4": add("miss_B", .3)  # FTF below the envelope grid at low rpm
    return e

out = {}
for n in sorted(base):
    ir, b, orr, fa, rab, bar = base[n]
    scale = .6 if n in ("net_09", "net_11", "net_13") else (.8 if n == "net_20" else 1.0)
    out[n] = {}
    for k, m in zip(K, M):
        e = extra(n, k)
        risk = lg(fa) - lg(.05)  # net-specific false-alarm tendency relative to a plain template net
        p = {
            "miss_IR": sg(lg(ir) + scale * SH_RACE[k] + e.get("miss_IR", 0)),
            "miss_B": sg(lg(b) + scale * SH_B[k] + e.get("miss_B", 0)),
            "miss_OR": sg(lg(orr) + scale * SH_RACE[k] + e.get("miss_OR", 0)),
            "false_alarms": sg((lg(fa) if k == "T1" else lg(FA_BASE[k]) + .7 * risk) + e.get("false_alarms", 0)),
            "races_as_ball": sg(lg(rab) + SH_RAB[k] + e.get("races_as_ball", 0)),
            "ball_as_races": sg(lg(bar) + SH_BAR[k] + e.get("ball_as_races", 0)),
        }
        if n == "net_25": p["miss_OR"] = max(p["miss_OR"], .88)
        if n == "net_08" and k == "T3": p["miss_IR"] = p["miss_OR"] = .93
        if k == "T3": del p["miss_B"], p["ball_as_races"]
        out[n][m] = {o: round(min(.97, max(.03, v)), 3) for o, v in p.items()}

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "predictions.json")
with open(path, "w") as f: json.dump(out, f, indent=1)
print(len(out), sum(len(v) for x in out.values() for v in x.values()))
