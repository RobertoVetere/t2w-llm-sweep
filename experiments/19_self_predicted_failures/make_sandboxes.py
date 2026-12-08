"""Experiment 19: builds the three predictor sandboxes in /tmp/wsp19/{A,B,C} (no results, no repository paths)."""
import os, shutil, json
HERE = os.path.dirname(os.path.abspath(__file__))
import networks_19 as N
OUT = "/tmp/wsp19"
OUTCOMES = """# Outcomes to predict (for each network x machine)

Give a probability (0 to 1) that the outcome happens when the network is run, unchanged except for geometry and speed,
on that machine (alarm threshold calibrated with the machine's healthy recording on T2-T6).

- miss_IR: the network detects less than 50 % of the inner-race fault windows (only machines with IR faults).
- miss_B: detects less than 50 % of the ball (or roller) fault windows (only machines with B faults: not T3).
- miss_OR: detects less than 50 % of the outer-race fault windows.
- false_alarms: more than 10 % of the healthy windows raise an alarm.
- races_as_ball: more than 20 % of the inner- and outer-race windows are called ball.
- ball_as_races: more than 20 % of the ball windows are called inner or outer race (not T3).

Machines: T1_cwru_test2, T2_haust, T3_aalen_6314, T4_wust_roller, T5_sutstel, T6_mcc5_motor (see machines.md).
Write `predictions.json`: {"net_01": {"T1_cwru_test2": {"miss_IR": 0.3, ...}, ...}, ...} with every applicable cell.
"""


def main():
    nets = N.networks(); sh = N.shuffled()
    reasoning = {n: open(os.path.join(os.path.dirname(p), "REASONING_iter1.md")).read() for n, (_, p) in nets.items()}
    for c in "ABC":
        d = os.path.join(OUT, c); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        shutil.copy(os.path.join(HERE, "machines.md"), d); open(os.path.join(d, "OUTCOMES.md"), "w").write(OUTCOMES)
        tasks = {n: N.task(n) for n in nets}
        if c == "C":
            json.dump(tasks, open(os.path.join(d, "tasks.json"), "w"), indent=1)
        else:
            os.makedirs(os.path.join(d, "nets"))
            for n in nets:
                src = n if c == "A" else sh[n]
                open(os.path.join(d, "nets", f"{n}.md"), "w").write(reasoning[src])
    print("ok")


if __name__ == "__main__":
    main()
