import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ES = len(sys.argv) > 1 and sys.argv[1] == "es"
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#666666","xtick.color":"#666666","ytick.color":"#666666"})
import os
OUT=os.path.dirname(os.path.abspath(__file__))+'/'
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments", "05_cross_machine") + "/"
H = json.load(open(D+"results_haust.json")); V = json.load(open(D+"results_pilot_vit.json")); Vb = json.load(open(D+"results_pilot_vit_baseline.json"))
BLUE, ORANGE = "#257de0", "#f47230"
m = lambda r: (np.mean([x["balanced_acc"] for x in r]), np.std([x["balanced_acc"] for x in r])) if isinstance(r, list) else (r["balanced_acc"], 0)
fa = lambda r: (np.mean([int(x["false_alarms"].split("/")[0]) / int(x["false_alarms"].split("/")[1]) for x in r]) if isinstance(r, list)
                else int(r["false_alarms"].split("/")[0]) / int(r["false_alarms"].split("/")[1]))
L = (["LLM, sin datos (v1)", "LLM, iteración 3 + línea base", "Gradiente: red escrita + ajuste", "Gradiente: corrección lineal", "Gradiente: CNN"] if ES else
     ["LLM, no data (v1)", "LLM, iteration 3 + healthy baseline", "Gradient: written net + fine-tuning", "Gradient: linear probe", "Gradient: CNN"])
rowsH = [H["v1"], H["iter3_baseline"], H["hand_ft"], H["residual_only"], H["cnn_raw"]]
rowsV = [V["v1"], Vb["iter3_scaled"], V["hand_ft"], V["residual_only"], V["cnn"]]
col = [BLUE, BLUE, ORANGE, ORANGE, ORANGE]
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True, gridspec_kw={"width_ratios": [1, 1, 0.8]})
y = np.arange(5)[::-1]
for k, (rows, t) in enumerate([(rowsH, "HAUST-LDV (clean, Aug 2026)" if not ES else "HAUST-LDV (limpia, ago 2026)"),
                               (rowsV, "VIT (pilot)" if not ES else "VIT (piloto)")]):
    for i, r in enumerate(rows):
        mu, sd = m(r)
        ax[k].barh(y[i], 100*mu, xerr=100*sd if sd else None, color=col[i], height=0.62, capsize=2, error_kw={"elinewidth":0.8})
        lab = f"{100*mu:.1f}"; ax[k].text(100*mu + (100*sd if sd else 0) + 1.5, y[i], lab.replace(".", ",") if ES else lab, va="center", fontsize=8)
    ax[k].axvline(25, color="#9c9c9c", lw=0.8, ls=":"); ax[k].set_xlim(0, 110); ax[k].set_title(t, fontsize=9)
    ax[k].set_xlabel("Exactitud equilibrada (%)" if ES else "Balanced accuracy (%)")
for i, r in enumerate(rowsH):
    v = 100*fa(r); ax[2].barh(y[i], v, color=col[i], height=0.62); ax[2].text(v + 1.5, y[i], f"{v:.0f}", va="center", fontsize=8)
ax[2].set_xlim(0, 115); ax[2].set_title("HAUST-LDV", fontsize=9); ax[2].set_xlabel("Falsas alarmas (%)" if ES else "False alarms (%)")
ax[0].set_yticks(y, L)
for a in ax: a.grid(axis="x", color="#e5e5e5", lw=0.6); a.set_axisbelow(True)
fig.legend(handles=[Patch(color=BLUE, label="LLM, sin gradientes" if ES else "LLM, no gradients"),
                    Patch(color=ORANGE, label="Gradiente con los 20 casos de CWRU" if ES else "Gradient descent on the 20 CWRU cases")],
           loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.6, 1.06))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT+"transfer_es.pdf" if ES else OUT+"transfer.pdf", bbox_inches="tight")
fig.savefig(OUT+"transfer_es.png" if ES else OUT+"transfer.png", dpi=170, bbox_inches="tight")
