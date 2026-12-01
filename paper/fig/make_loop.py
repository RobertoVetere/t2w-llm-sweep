import os, sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
ES = len(sys.argv) > 1 and sys.argv[1] == "es"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
r = json.load(open(OUT + "../../experiments/06_automated_loop/results.json"))
BLUE, LBLUE, ORANGE = "#257de0", "#9cc4f2", "#f47230"
names = ({"T1_cwru_test2": "CWRU prueba 2\n(misma máquina)", "T2_haust": "HAUST-LDV\n(ago 2026)", "T3_aalen_6314": "HS Aalen\n(oct 2026)", "T4_wust_roller": "WUST rodillos\n(nov 2026)"} if ES else
         {"T1_cwru_test2": "CWRU test 2\n(same machine)", "T2_haust": "HAUST-LDV\n(Aug 2026)", "T3_aalen_6314": "HS Aalen\n(Oct 2026)", "T4_wust_roller": "WUST rollers\n(Nov 2026)"})
fig, ax = plt.subplots(figsize=(6.8, 2.9))
for i, (t, R) in enumerate(r["targets"].items()):
    key = "loop_baseline" if R["summary"].get("loop_baseline") else "loop"
    draws = [R["draws"][k][key]["balanced_acc"] for k in sorted(R["draws"])]
    g = R["summary"]["best_gradient"]
    gv = [np.mean([x["balanced_acc"] for x in R["draws"][k][g]]) for k in sorted(R["draws"])]
    x = i * 3.2
    ax.bar(x, 100 * np.mean(draws), 0.8, color=BLUE)
    ax.scatter(np.full(5, x) + np.linspace(-0.25, 0.25, 5), 100 * np.array(draws), s=14, color="white", edgecolor="#191919", lw=0.7, zorder=3)
    ax.bar(x + 0.9, 100 * R["v1"]["balanced_acc"], 0.8, color=LBLUE)
    ax.bar(x + 1.8, 100 * np.mean(gv), 0.8, color=ORANGE)
    ax.scatter(np.full(5, x + 1.8) + np.linspace(-0.25, 0.25, 5), 100 * np.array(gv), s=14, color="white", edgecolor="#191919", lw=0.7, zorder=3)
    for xx, v in [(x, np.mean(draws)), (x + 0.9, R["v1"]["balanced_acc"]), (x + 1.8, np.mean(gv))]:
        s = f"{100*v:.0f}"; ax.text(xx, 4, s, ha="center", fontsize=8, color="white", fontweight="bold")
ax.axhline(25, color="#9c9c9c", lw=0.8, ls=":")
ax.set_xticks([i * 3.2 + 0.9 for i in range(4)], [names[t] for t in r["targets"]])
ax.set_ylim(0, 108); ax.set_ylabel("Exactitud equilibrada (%)" if ES else "Balanced accuracy (%)")
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
h = [Line2D([], [], color=BLUE, lw=6, label="LLM, bucle automático (5 sorteos)" if ES else "LLM, automated loop (5 draws)"),
     Line2D([], [], color=LBLUE, lw=6, label="LLM v1, sin datos" if ES else "LLM v1, no data"),
     Line2D([], [], color=ORANGE, lw=6, label="Mejor gradiente, mismos 20 casos" if ES else "Best gradient method, same 20 cases"),
     Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#191919", label="un sorteo" if ES else "one draw")]
ax.legend(handles=h, frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
fig.tight_layout(); fig.savefig(OUT + ("loop_es.pdf" if ES else "loop.pdf"), bbox_inches="tight")
fig.savefig(OUT + ("loop_es.png" if ES else "loop.png"), dpi=170, bbox_inches="tight")
