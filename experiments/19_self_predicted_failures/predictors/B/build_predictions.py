import json
M = ["T1_cwru_test2","T2_haust","T3_aalen_6314","T4_wust_roller","T5_sutstel","T6_mcc5_motor"]
# base for a "standard" net: IR/OR envelope templates (weighted mean of lines, TAU), v1 ball template
BASE = {
 "T1_cwru_test2": dict(miss_IR=.22, miss_B=.82, miss_OR=.22, false_alarms=.06, races_as_ball=.08, ball_as_races=.20),
 "T2_haust":      dict(miss_IR=.40, miss_B=.80, miss_OR=.35, false_alarms=.15, races_as_ball=.15, ball_as_races=.25),
 "T3_aalen_6314": dict(miss_IR=.60, miss_OR=.55, false_alarms=.30, races_as_ball=.40),
 "T4_wust_roller":dict(miss_IR=.65, miss_B=.82, miss_OR=.55, false_alarms=.25, races_as_ball=.25, ball_as_races=.35),
 "T5_sutstel":    dict(miss_IR=.55, miss_B=.82, miss_OR=.50, false_alarms=.22, races_as_ball=.18, ball_as_races=.25),
 "T6_mcc5_motor": dict(miss_IR=.55, miss_B=.85, miss_OR=.50, false_alarms=.25, races_as_ball=.18, ball_as_races=.22),
}
T1 = "T1_cwru_test2"
def m(t1, other, **spec):
    """modifier: t1 value on T1, other elsewhere, spec overrides per machine"""
    d = {k: other for k in M}; d[T1] = t1; d.update(spec); return d
# IR sensitivity (BPFI-only / normalised by fundamental = more sensitive; many diluting lines = less)
IR = {"16":-.08,"18":-.08,"03":-.05,"14":-.03,"21":-.03,"11":-.02,"02":-.02,"13":-.10,
      "05":.04,"07":.04,"08":.04,"10":.04,"17":.04,"28":.06,"09":.08,"27":.08}
OR = {"19":-.05,"06":.03,"02":-.03,"03":.05,"27":.08,"13":-.10,"26":-.02,"12":-.02,"08":-.02,"09":-.02,
      "21":-.02,"07":.03,"10":.03,"17":.03,"11":-.02,"15":.03,"18":-.06,"28":.03}
B = {"01":m(-.15,-.08),"04":m(-.20,-.05),"13":m(-.30,-.15),"20":m(-.12,-.06),"22":m(-.15,-.08),
     "23":m(-.12,-.05,T4_wust_roller=0,T5_sutstel=-.02),"24":m(-.30,-.10,T6_mcc5_motor=0),
     "25":m(-.15,-.08),"29":m(-.12,-.06),"30":m(-.30,-.10,T4_wust_roller=-.04,T5_sutstel=-.06,T6_mcc5_motor=-.04)}
FA = {"13":m(.20,.08),"04":m(.05,.15,T6_mcc5_motor=.25,T2_haust=.18),"24":m(.06,.12,T6_mcc5_motor=.20),
      "30":m(.03,.10,T6_mcc5_motor=.15),"02":m(.06,.04),"20":m(.02,.02),"22":m(.02,.03),
      "25":m(.02,.03,T3_aalen_6314=.08),"29":m(.02,.03,T3_aalen_6314=.08),"01":m(.02,.02),"23":m(.02,.02),
      "03":m(-.03,-.03),"11":m(-.03,-.03,T3_aalen_6314=-.06),"19":m(-.03,-.03)}
RAB = {"04":m(.20,.25),"24":m(.25,.30),"30":m(.10,.15),"20":m(.15,.05,T3_aalen_6314=-.10),
       "25":m(.12,.12,T3_aalen_6314=.15,T4_wust_roller=.15),"22":m(.05,.08,T4_wust_roller=.12),
       "29":m(.03,.10,T3_aalen_6314=.15,T4_wust_roller=.12),"01":m(.10,.08),"23":m(.05,.03),"13":m(.10,.10),
       "05":m(.02,.02),"11":m(0,0,T3_aalen_6314=-.05)}
BAR = {"13":.12,"02":.08,"05":-.08,"18":.03,"19":.03,"01":-.03,"22":-.03,"25":-.03,"29":-.03,"20":-.03,"23":-.03,
       "04":-.05,"24":-.05,"30":-.05}
pred = {}
for i in range(1,31):
    n = f"{i:02d}"; pred["net_"+n] = {}
    for mc in M:
        cell = dict(BASE[mc]); half = 1.0 if mc == T1 else 0.6
        cell["miss_IR"] += IR.get(n,0)*half
        cell["miss_OR"] += OR.get(n,0)*half
        if "miss_B" in cell and n in B: cell["miss_B"] += B[n][mc]
        if n in FA: cell["false_alarms"] += FA[n][mc]
        if n in RAB: cell["races_as_ball"] += RAB[n][mc]
        if "ball_as_races" in cell: cell["ball_as_races"] += BAR.get(n,0)
        # net-specific structural cases
        if n == "05":   # no OR template at all: OR logit constant 0
            cell["miss_OR"] = .97
        if n == "19" and mc == "T3_aalen_6314":  # shaft-harmonic filter drops BPFI/BPFO on 6314
            cell["miss_IR"] += .25; cell["miss_OR"] += .20
        if n == "27" and mc in ("T3_aalen_6314","T4_wust_roller"):  # overlap check may raise at build time
            for k in ("miss_IR","miss_OR","miss_B"):
                if k in cell: cell[k] += .12
        if n == "13" and mc != T1:  # scale-invariant envelope: better transfer
            cell["miss_IR"] -= .05; cell["miss_OR"] -= .05
        if n in ("04","24","30") and mc == "T6_mcc5_motor":  # calibration on impulsive/tonal gearbox raises threshold
            cell["miss_IR"] += .05; cell["miss_OR"] += .05
        pred["net_"+n][mc] = {k: round(min(.98, max(.02, v)), 3) for k, v in cell.items()}
json.dump(pred, open("/tmp/wsp19/B/predictions.json","w"), indent=1)
print(sum(len(c) for v in pred.values() for c in v.values()))
