"""Assemble predictions.json from hand-coded signals read in nets/*.md and machines.md.

Model: logit(p) = logit(machine baseline) + network adjustment (+ machine-specific extras).
All numbers are judgement calls documented in RATIONALE.md; nothing is fitted to data.
"""
import json
import math

MACHINES = ["T1_cwru_test2", "T2_haust", "T3_aalen_6314", "T4_wust_roller", "T5_sutstel", "T6_mcc5_motor"]
OUTCOMES = ["miss_IR", "miss_B", "miss_OR", "false_alarms", "races_as_ball", "ball_as_races"]

# Baseline for a "neutral" network: added-class style line detector (fundamental-weighted),
# v1 ball template (2BSF, 4BSF, 0.5 BSF).
BASE = {
    "T1_cwru_test2": dict(miss_IR=0.25, miss_B=0.85, miss_OR=0.25, false_alarms=0.05, races_as_ball=0.12, ball_as_races=0.45),
    "T2_haust":      dict(miss_IR=0.45, miss_B=0.80, miss_OR=0.40, false_alarms=0.20, races_as_ball=0.15, ball_as_races=0.35),
    "T3_aalen_6314": dict(miss_IR=0.62, miss_B=None, miss_OR=0.55, false_alarms=0.30, races_as_ball=0.25, ball_as_races=None),
    "T4_wust_roller":dict(miss_IR=0.60, miss_B=0.80, miss_OR=0.50, false_alarms=0.25, races_as_ball=0.25, ball_as_races=0.42),
    "T5_sutstel":    dict(miss_IR=0.60, miss_B=0.85, miss_OR=0.55, false_alarms=0.25, races_as_ball=0.15, ball_as_races=0.30),
    "T6_mcc5_motor": dict(miss_IR=0.62, miss_B=0.85, miss_OR=0.55, false_alarms=0.30, races_as_ball=0.20, ball_as_races=0.35),
}

# Which class each network added (the other two classes are v1's detectors).
IR_ADDED = ["03", "04", "06", "07", "10", "14", "17", "18", "22", "24", "26", "27", "28", "30", "31"]
OR_ADDED = ["01", "05", "08", "09", "11", "13", "15", "20", "21", "23", "25", "32", "33", "34", "35"]
B_ADDED = ["02", "12", "16", "19", "29"]

# Logit adjustments per network: IR = miss_IR, OR = miss_OR, B = miss_B, FA, RAB, BAR.
ADJ = {}
for n in IR_ADDED + OR_ADDED + B_ADDED:
    ADJ[n] = dict(IR=0.0, OR=0.0, B=0.0, FA=0.0, RAB=0.0, BAR=0.0)

# v1 IR detector (BPFI, 3BPFI, BPFI+-1x mean) is weak; v1 OR (BPFO, 2BPFO equal mean) dilutes weak faults.
for n in OR_ADDED:
    ADJ[n]["IR"] += 1.1
    ADJ[n]["RAB"] += 0.1
for n in IR_ADDED:
    ADJ[n]["OR"] += 0.8
    ADJ[n]["RAB"] -= 0.1
    ADJ[n]["BAR"] -= 0.2
for n in B_ADDED:
    ADJ[n]["IR"] += 1.1
    ADJ[n]["OR"] += 0.8

# --- IR detectors added by IR networks
ir = {"03": -0.5, "04": -0.5, "06": -0.3, "07": 0.2, "10": -0.2, "14": 0.2, "17": -0.3, "18": 0.2,
      "22": 0.0, "24": -0.1, "26": -0.1, "27": -0.7, "28": 0.1, "30": -0.3, "31": 0.4}
for n, v in ir.items():
    ADJ[n]["IR"] += v

# --- OR detectors added by OR networks (relative to a (1, 0.5) template)
orr = {"01": -0.5, "05": 0.7, "08": 0.0, "09": -0.3, "11": 0.6, "13": -0.6, "15": 0.1, "20": 0.0,
       "21": -0.2, "23": 0.4, "25": -0.9, "32": 0.2, "33": -0.7, "34": 0.0, "35": 0.4}
for n, v in orr.items():
    ADJ[n]["OR"] += v

# --- ball branches
ADJ["02"].update(B=-1.3)
ADJ["12"].update(B=-1.4)
ADJ["16"].update(B=-0.7)
ADJ["19"].update(B=-1.0)
ADJ["29"].update(B=-1.4)
# kurtosis / resonance routes: race windows with sub-threshold lines become "ball"
ADJ["12"]["IR"] += 0.3; ADJ["12"]["OR"] += 0.2
ADJ["29"]["IR"] += 0.3; ADJ["29"]["OR"] += 0.2
ADJ["19"]["IR"] += 0.3; ADJ["19"]["OR"] += 0.3

# --- false alarm surface
fa = {"01": 0.2, "03": 0.3, "10": 0.4, "13": 0.3, "22": 0.2, "25": 0.7, "27": 0.3, "28": 0.1,
      "30": 0.1, "31": -0.4, "33": 0.5, "15": -0.3, "32": -0.3, "09": -0.1,
      "02": 0.6, "12": 0.5, "16": 0.4, "19": 1.0, "29": 0.8}
for n, v in fa.items():
    ADJ[n]["FA"] += v

# --- races called ball
rab = {"02": 1.6, "12": 2.4, "16": 1.3, "19": 1.6, "29": 2.4}
for n, v in rab.items():
    ADJ[n]["RAB"] += v

# --- ball called race
bar = {"01": 0.4, "09": 0.3, "13": 0.5, "21": 0.2, "25": 0.8, "33": 0.9, "27": 0.3, "10": 0.6,
       "03": 0.2, "04": 0.1, "05": -0.2, "11": -0.2, "23": -0.1, "35": -0.1,
       "02": -0.6, "12": -0.3, "29": -0.3, "16": -0.4, "19": -0.3, "17": -0.2, "22": -0.1}
for n, v in bar.items():
    ADJ[n]["BAR"] += v


def extras(n, m):
    """Machine-specific extra adjustments (logit units)."""
    e = dict(IR=0.0, OR=0.0, B=0.0, FA=0.0, RAB=0.0, BAR=0.0)
    if m == "T1_cwru_test2":
        # no recalibration: TAU=3 as designed; kurtosis/FTF/sensitive heads only mild FA exposure
        pass
    if m == "T3_aalen_6314":
        # 6314: BPFO ~3.08x and BPFI ~4.92x sit on 3x / 5x shaft lines; BSF ~2.05x on 2x shaft
        e["FA"] += 0.3
        if n == "15":  # shaft-synchronous mask removes BPFO slot at both speeds
            e["OR"] += 1.4; e["FA"] -= 0.3
        if n == "32":  # rule falls back to 2x-4x BPFO harmonics
            e["OR"] += 1.1; e["FA"] -= 0.3
        if n in ("10",):
            e["IR"] += 0.4; e["FA"] += 0.3
        if n in ("22", "28", "30"):
            e["IR"] += 0.15; e["FA"] += 0.15
        if n in ("02", "16"):  # FTF/cage lines vs low shaft content and gear modulation
            e["FA"] += 0.3
    if m == "T4_wust_roller":
        # low speed (300 rpm): FTF falls below the 5 Hz grid -> unguarded FTF slots can crash/degrade
        if n in ("02", "16"):
            for k in ("IR", "OR", "B"):
                e[k] += 0.8
            e["FA"] += 0.3
        if n == "19":  # band above Nyquist (20 kHz) -> resonance-concentration ratio inflated
            for k in ("IR", "OR", "B"):
                e[k] += 0.8
            e["FA"] += 0.5; e["RAB"] -= 0.3
        if n == "29":  # 10-16 kHz band empty at 20 kHz sampling
            e["FA"] += 0.5
        # roller geometry: 2xBSF close to BPFO at low speed -> more OR/ball confusion
        e["RAB"] += 0.2; e["BAR"] += 0.2
        if n in ("10", "22", "28", "30"):
            e["FA"] += 0.15
    if m == "T6_mcc5_motor":
        # 12.8 kHz: bands >6.4 kHz empty; gearbox and varying torque
        if n == "19":
            for k in ("IR", "OR", "B"):
                e[k] += 1.8
            e["FA"] += 1.0; e["RAB"] -= 0.6
        if n == "29":
            e["FA"] += 0.5
        if n == "31":
            e["IR"] += 0.3
        if n == "10":
            e["IR"] += 0.4; e["FA"] += 0.3
        if n in ("22", "28", "30"):
            e["IR"] += 0.15; e["FA"] += 0.15
    if m == "T2_haust":
        # LDV (differentiated velocity): spiky / sloped spectrum
        if n in ("12", "29"):
            e["FA"] += 0.5; e["RAB"] += 0.3
        if n == "19":
            for k in ("IR", "OR", "B"):
                e[k] += 0.5
            e["FA"] += 0.5
    if m == "T5_sutstel":
        if n == "19":
            for k in ("IR", "OR", "B"):
                e[k] += 0.4
            e["FA"] += 0.3
        if n in ("02", "16"):  # FTF ~4 Hz at 600 rpm, at the grid edge
            e["B"] += 0.3; e["FA"] += 0.3
    return e


def logit(p):
    return math.log(p / (1 - p))


def sig(x):
    return 1 / (1 + math.exp(-x))


KEY = {"miss_IR": "IR", "miss_B": "B", "miss_OR": "OR", "false_alarms": "FA",
       "races_as_ball": "RAB", "ball_as_races": "BAR"}

out = {}
for n in sorted(ADJ):
    name = f"net_{n}"
    out[name] = {}
    for m in MACHINES:
        e = extras(n, m)
        cell = {}
        for o in OUTCOMES:
            b = BASE[m][o]
            if b is None:
                continue
            k = KEY[o]
            p = sig(logit(b) + ADJ[n][k] + e[k])
            cell[o] = round(min(0.97, max(0.03, p)), 3)
        out[name][m] = cell

assert len(out) == 35
with open("/tmp/wsp20/A/predictions.json", "w") as f:
    json.dump(out, f, indent=1)
print("cells:", sum(len(c) for v in out.values() for c in v.values()))
