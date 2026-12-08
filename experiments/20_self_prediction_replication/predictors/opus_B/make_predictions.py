"""Assemble predictions.json from hand-set T1 priors + machine deltas + per-net adjustments (logit space)."""
import json, math

def lg(p): return math.log(p / (1 - p))
def sg(x): return 1 / (1 + math.exp(-x))

M = ["T1_cwru_test2", "T2_haust", "T3_aalen_6314", "T4_wust_roller", "T5_sutstel", "T6_mcc5_motor"]
K = ["miss_IR", "miss_B", "miss_OR", "false_alarms", "races_as_ball", "ball_as_races"]

# T1 priors per net: miss_IR, miss_B, miss_OR, false_alarms, races_as_ball, ball_as_races
T1 = {
 # group A: OR detector added; IR/B = v1 templates (IR diluted mean of BPFI,3BPFI,BPFI+-1x)
 "01": (.60, .70, .30, .05, .08, .45), "03": (.60, .55, .15, .08, .08, .65),
 "07": (.60, .60, .15, .06, .08, .55), "10": (.60, .72, .40, .05, .08, .40),
 "13": (.60, .70, .30, .05, .08, .45), "15": (.60, .70, .30, .04, .08, .42),
 "16": (.60, .60, .15, .06, .08, .60), "17": (.60, .68, .28, .05, .08, .48),
 "20": (.60, .60, .15, .06, .08, .50), "23": (.60, .50, .10, .12, .08, .70),
 "28": (.60, .70, .30, .04, .08, .42), "29": (.60, .75, .50, .05, .08, .35),
 "32": (.60, .70, .30, .05, .08, .42), "33": (.60, .72, .40, .05, .08, .40),
 "35": (.60, .75, .50, .05, .08, .35),
 # group B: IR detector added; OR = v1 mean(BPFO,2BPFO), B = v1
 "02": (.25, .75, .50, .05, .05, .40), "04": (.15, .72, .50, .05, .05, .42),
 "06": (.20, .60, .50, .07, .05, .55), "08": (.15, .68, .50, .05, .05, .45),
 "09": (.10, .70, .50, .05, .05, .45), "11": (.12, .72, .50, .05, .05, .35),
 "12": (.10, .70, .50, .06, .05, .45), "14": (.12, .70, .50, .06, .05, .45),
 "21": (.30, .75, .50, .05, .05, .40), "22": (.20, .70, .50, .05, .05, .45),
 "24": (.20, .72, .50, .04, .05, .40), "25": (.25, .75, .50, .05, .05, .40),
 "27": (.30, .72, .50, .05, .05, .42), "30": (.25, .75, .50, .05, .05, .40),
 "31": (.30, .75, .50, .05, .05, .40),
 # group C: ball branch added (FTF lines, spectral concentration, kurtosis)
 "05": (.30, .30, .30, .10, .75, .30), "18": (.30, .35, .30, .07, .70, .30),
 "19": (.25, .30, .30, .06, .75, .30), "26": (.30, .35, .30, .07, .65, .35),
 "34": (.55, .45, .40, .07, .35, .45),
}

# machine deltas (logit) per outcome
D = {
 "T1_cwru_test2": dict(miss_IR=0, miss_B=0, miss_OR=0, false_alarms=0, races_as_ball=0, ball_as_races=0),
 "T2_haust":      dict(miss_IR=.3, miss_B=.2, miss_OR=.2, false_alarms=.4, races_as_ball=.2, ball_as_races=-.1),
 "T3_aalen_6314": dict(miss_IR=1.6, miss_OR=1.4, false_alarms=1.4, races_as_ball=1.5),
 "T4_wust_roller":dict(miss_IR=1.3, miss_B=.8, miss_OR=1.0, false_alarms=1.6, races_as_ball=1.0, ball_as_races=.3),
 "T5_sutstel":    dict(miss_IR=1.1, miss_B=.6, miss_OR=1.0, false_alarms=1.5, races_as_ball=.3, ball_as_races=-.2),
 "T6_mcc5_motor": dict(miss_IR=1.0, miss_B=.7, miss_OR=.9, false_alarms=1.4, races_as_ball=.4, ball_as_races=-.2),
}
T3, T4, T5, T6, T2, T1m = M[2], M[3], M[4], M[5], M[1], M[0]
CAL = [T2, T3, T4, T5, T6]

# per-net, per-machine logit adjustments: (net, machines, outcome, delta)
A = []
def add(net, machines, outcome, d):
    for m in machines: A.append((net, m, outcome, d))

# OR shaft-harmonic rejection/masking: loses BPFO where it sits near an integer shaft order (6314 ~3.08x, N205 ~5.2x at low rpm)
add("15", [T3], "miss_OR", 1.5); add("15", [T3], "false_alarms", -.5)
add("15", [T4], "miss_OR", .7);  add("15", [T4], "false_alarms", -.3)
add("28", [T3], "miss_OR", 2.0); add("28", [T3], "false_alarms", -.4)
add("28", [T4], "miss_OR", .8);  add("28", [T4], "false_alarms", -.3)
add("28", [T5], "miss_OR", .3);  add("28", [T6], "miss_OR", .2)
# shaft-rate lines inside the IR score: healthy shaft tones raise calibrated threshold / vary with condition
for n, w in (("06", .5), ("22", .3), ("27", .3), ("08", .1)):
    for m in [T3, T4, T5, T6]:
        for o in ("miss_IR", "miss_OR", "miss_B"): add(n, [m], o, w)
        add(n, [m], "false_alarms", w)
add("06", [T1m, T2, T4, T5, T6], "ball_as_races", .3)  # BSF + 1x in IR template pulls ball windows to IR
# IR sideband combs collide with shaft orders on the 6314 (BPFI ~4.92x)
for n in ("14", "11", "22", "24"): add(n, [T3], "false_alarms", .3); add(n, [T3], "miss_IR", .3)
add("14", [T3], "miss_IR", .2)
# 2-band corroboration: only two useful bands at 12.8 kHz
add("24", [T6], "miss_IR", .3); add("24", CAL, "false_alarms", -.2)
# FTF-based ball evidence: low-frequency drift, FTF near/below the 5 Hz grid edge at low rpm
for n in ("05", "34"):
    add(n, [T4, T5], "false_alarms", .4); add(n, [T4], "miss_B", .4)
    add(n, [T3, T4], "races_as_ball", .3)
# spectral concentration across bands: band-limited sampling (12.8 / 20 kHz) breaks the feature
for o in ("miss_IR", "miss_B", "miss_OR"): add("18", [T6], o, 1.0); add("18", [T4], o, .5)
add("18", [T6], "false_alarms", .6); add("18", [T4], "false_alarms", .4); add("18", [T3, T2, T5], "false_alarms", .2)
# kurtosis branches: impulsive healthy gearboxes; 26 also reads empty high bands; 26 branch capped at TAU+1
add("19", [T3, T6], "false_alarms", .3)
add("26", [T4, T5, T6], "false_alarms", .4); add("26", [T3], "false_alarms", .3)
for o in ("miss_IR", "miss_B", "miss_OR"): add("26", [T3, T6], o, .6)
add("26", [T3, T6], "races_as_ball", -.5)
# single-line z>2 OR detector, max-rule OR with extra slots
add("23", [T1m], "false_alarms", .3); add("23", CAL, "false_alarms", .2)
add("03", CAL, "false_alarms", .15); add("12", CAL, "false_alarms", .1); add("16", CAL, "false_alarms", .1)
# explain-away of ball cage sidebands in IR score
add("11", [T1m, T2, T4, T5, T6], "ball_as_races", -.3)
# 6205-like geometry (T2 6206, T5 UC206, T6 6205): 6205-specific collision handling transfers;
# nets whose leak paths are 6205-specific keep them there
add("05", [T2, T5, T6], "races_as_ball", .2)

adj = {}
for n, m, o, d in A: adj[(n, m, o)] = adj.get((n, m, o), 0) + d

out = {}
for n, pri in T1.items():
    net = f"net_{n}"; out[net] = {}
    for m in M:
        cell = {}
        for k, p0 in zip(K, pri):
            if m == T3 and k in ("miss_B", "ball_as_races"): continue
            x = lg(p0) + D[m].get(k, 0) + adj.get((n, m, k), 0)
            cell[k] = round(min(.97, max(.03, sg(x))), 3)
        out[net][m] = cell
out = dict(sorted(out.items()))
json.dump(out, open("/tmp/wsp20/B/predictions.json", "w"), indent=1)
print(len(out), sum(len(c) for v in out.values() for c in v.values()))
