"""Assemble predictions.json from repair type x machine priors (no data used)."""
import json

M = ["T1_cwru_test2", "T2_haust", "T3_aalen_6314", "T4_wust_roller", "T5_sutstel", "T6_mcc5_motor"]
# Baseline (physics network, before repair-specific adjustment)
BASE = {
    "T1_cwru_test2":  dict(miss_IR=0.20, miss_B=0.55, miss_OR=0.12, false_alarms=0.20, races_as_ball=0.20, ball_as_races=0.45),
    "T2_haust":       dict(miss_IR=0.45, miss_B=0.65, miss_OR=0.35, false_alarms=0.25, races_as_ball=0.30, ball_as_races=0.45),
    "T3_aalen_6314":  dict(miss_IR=0.55, miss_OR=0.45, false_alarms=0.35, races_as_ball=0.35),
    "T4_wust_roller": dict(miss_IR=0.65, miss_B=0.75, miss_OR=0.55, false_alarms=0.35, races_as_ball=0.35, ball_as_races=0.40),
    "T5_sutstel":     dict(miss_IR=0.55, miss_B=0.70, miss_OR=0.45, false_alarms=0.35, races_as_ball=0.35, ball_as_races=0.40),
    "T6_mcc5_motor":  dict(miss_IR=0.60, miss_B=0.70, miss_OR=0.50, false_alarms=0.45, races_as_ball=0.40, ball_as_races=0.45),
}
# Repair effects on the dev rig; transfer at half strength to other machines (fixes tuned on CWRU).
EFFECT = {
    "inner-race": dict(miss_IR=-0.15, false_alarms=+0.05, races_as_ball=-0.03),
    "outer-race": dict(miss_OR=-0.10, false_alarms=+0.05, races_as_ball=-0.03),
    "ball":       dict(miss_B=-0.20, races_as_ball=+0.15, ball_as_races=-0.10, false_alarms=+0.05),
}
tasks = json.load(open("tasks.json"))
out = {}
for net, rep in sorted(tasks.items()):
    out[net] = {}
    for m in M:
        k = 1.0 if m == "T1_cwru_test2" else 0.5
        cell = {}
        for o, p in BASE[m].items():
            p = p + k * EFFECT[rep].get(o, 0.0)
            cell[o] = round(min(0.95, max(0.03, p)), 3)
        out[net][m] = cell
json.dump(out, open("predictions.json", "w"), indent=1)
print(len(out), sum(len(c) for n in out.values() for c in n.values()))
