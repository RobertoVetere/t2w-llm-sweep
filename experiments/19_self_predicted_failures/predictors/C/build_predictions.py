import json
tasks = json.load(open("tasks.json"))
# (IR-repaired value, ball-repaired value) per machine/outcome
P = {
 "T1_cwru_test2": dict(miss_IR=(.10,.15), miss_B=(.55,.35), miss_OR=(.12,.13), false_alarms=(.15,.22), races_as_ball=(.20,.45), ball_as_races=(.50,.35)),
 "T2_haust":      dict(miss_IR=(.30,.38), miss_B=(.65,.50), miss_OR=(.25,.27), false_alarms=(.20,.25), races_as_ball=(.30,.50), ball_as_races=(.55,.45)),
 "T3_aalen_6314": dict(miss_IR=(.50,.55), miss_OR=(.40,.42), false_alarms=(.25,.30), races_as_ball=(.35,.55)),
 "T4_wust_roller":dict(miss_IR=(.60,.65), miss_B=(.75,.60), miss_OR=(.50,.50), false_alarms=(.30,.35), races_as_ball=(.45,.60), ball_as_races=(.55,.50)),
 "T5_sutstel":    dict(miss_IR=(.50,.55), miss_B=(.70,.55), miss_OR=(.40,.42), false_alarms=(.30,.35), races_as_ball=(.40,.55), ball_as_races=(.55,.45)),
 "T6_mcc5_motor": dict(miss_IR=(.60,.65), miss_B=(.75,.62), miss_OR=(.55,.55), false_alarms=(.45,.50), races_as_ball=(.45,.60), ball_as_races=(.55,.50)),
}
out = {}
for net, rep in sorted(tasks.items()):
    i = 0 if rep == "inner-race" else 1
    out[net] = {m: {k: v[i] for k, v in d.items()} for m, d in P.items()}
json.dump(out, open("predictions.json", "w"), indent=1)
print(len(out), sum(len(c) for n in out.values() for c in n.values()))
