import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#666666","axes.labelcolor":"#191919","xtick.color":"#666666","ytick.color":"#666666"})
import os
OUT=os.path.dirname(os.path.abspath(__file__))+'/'
R=OUT+"../../experiments/04_online_weight_learning/"
B=json.load(open(R+"results_final_B.json"))
BLUE,ORANGE,GRAY="#257de0","#f47230","#9c9c9c"
# ---- Fig 1: clean test
g=B["gradiente_mismo_feedback"]
rows=[("Red desplegada (v1)",B["v1_desplegada"]["prueba2_12k_limpia"]["balanced_acc"],0,B["v1_desplegada"]["prueba2_12k_limpia"]["per_class"]["B"],"none"),
      ("CNN desde cero",*g["cnn"]["prueba2_12k_limpia"]["balanced_acc"],g["cnn"]["prueba2_12k_limpia"]["per_class_mean"]["B"],"grad"),
      ("Corrección lineal sobre espectro",*g["residual_only"]["prueba2_12k_limpia"]["balanced_acc"],g["residual_only"]["prueba2_12k_limpia"]["per_class_mean"]["B"],"grad"),
      ("Red escrita + ajuste por gradiente",*g["hand_ft"]["prueba2_12k_limpia"]["balanced_acc"],g["hand_ft"]["prueba2_12k_limpia"]["per_class_mean"]["B"],"grad"),
      ("LLM edita, iteración 2",B["llm_iter2"]["prueba2_12k_limpia"]["balanced_acc"],0,B["llm_iter2"]["prueba2_12k_limpia"]["per_class"]["B"],"llm"),
      ("LLM reescribe, iteración 3",B["llm_iter3"]["prueba2_12k_limpia"]["balanced_acc"],0,B["llm_iter3"]["prueba2_12k_limpia"]["per_class"]["B"],"llm")]
col={"none":GRAY,"grad":ORANGE,"llm":BLUE}
fig,ax=plt.subplots(1,2,figsize=(6.6,2.5),sharey=True,gridspec_kw={"width_ratios":[1.3,1]})
y=np.arange(len(rows))[::-1]
for i,(n,m,s,b,k) in enumerate(rows):
    ax[0].barh(y[i],100*m,xerr=100*s if s else None,color=col[k],height=0.62,capsize=2,error_kw={"elinewidth":0.8,"ecolor":"#191919"})
    ax[0].text(100*m+(100*s if s else 0)+1.2,y[i],f"{100*m:.1f}".replace(".",","),va="center",fontsize=8,color="#191919")
    ax[1].barh(y[i],100*b,color=col[k],height=0.62)
    ax[1].text(100*b+1.5,y[i],f"{100*b:.0f}",va="center",fontsize=8,color="#191919")
ax[0].set_yticks(y,[r[0] for r in rows]); ax[0].axvline(25,color=GRAY,lw=0.8,ls=":"); pass
ax[0].set_xlim(0,100); ax[1].set_xlim(0,100)
ax[0].set_xlabel("Exactitud equilibrada, 4 clases (%)"); ax[1].set_xlabel("Fallos de bola detectados (%)")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE,label="LLM, sin gradientes"),Patch(color=ORANGE,label="Descenso de gradiente (media ± de, 5 semillas)"),Patch(color=GRAY,label="Antes del feedback")],
           loc="upper center",ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(0.55,1.04))
for a in ax: a.grid(axis="x",color="#e5e5e5",lw=0.6); a.set_axisbelow(True)
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig(OUT+"clean_test_es.pdf",bbox_inches="tight")
# ---- Fig 2: what the LLM saw in the 20 cases
rows=[l.split("|") for l in open(R+"reports/iter3_features.txt").read().splitlines()[1:]]
cls,A,race=[],[],[]
for left,right in rows:
    c=left.split()[0]; v=right.split(); cls.append(c); A.append(float(v[0])); race.append(max(float(v[1]),float(v[2])))
A,race=np.array(A),np.array(race)
style={"Normal":(GRAY,"o","Sana"),"IR":(BLUE,"s","Pista interior"),"B":(ORANGE,"D","Bola"),"OR":("#00b894","^","Pista exterior")}
fig,ax=plt.subplots(figsize=(4.4,2.9))
ax.axvspan(0.075,0.8,ymin=0,ymax=1,color="#f5f5f5",zorder=0)
ax.axvline(0.075,color="#666666",lw=0.8,ls="--"); ax.axhline(2.5,color="#666666",lw=0.8,ls="--")
for c in ["Normal","IR","B","OR"]:
    m=np.array(cls)==c; co,mk,lb=style[c]
    ax.scatter(A[m],race[m],s=34,marker=mk,color=co,edgecolor="white",linewidth=0.8,label=lb,zorder=3)
miss=[i for i in range(20) if (cls[i]=="B" and race[i]>5) or (cls[i]=="OR" and race[i]<2.5)]
for i in miss: ax.scatter(A[i],race[i],s=110,facecolor="none",edgecolor="#191919",lw=0.8,zorder=4)
ax.set_xscale("log"); ax.set_xlim(0.035,0.8)
from matplotlib.ticker import FixedLocator,NullLocator
ax.xaxis.set_major_locator(FixedLocator([0.05,0.1,0.2,0.5])); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticklabels(["0,05","0,1","0,2","0,5"]); ax.set_ylim(-0.5,11.5)
ax.set_xlabel("Nivel de vibración $A$ (media de $|x|$ bajo 5,5 kHz, g)"); ax.set_ylabel("Línea de pista más fuerte (z robusto)")
ax.text(0.078,10.8,"vibra más que una sana",fontsize=7,color="#666666"); ax.text(0.037,2.8,"hay línea de pista",fontsize=7,color="#666666")
ax.annotate("sin línea de pista, pero vibra:\nbola, por exclusión",xy=(0.2,1.0),xytext=(0.42,0.9),fontsize=7,color="#191919",ha="center",va="center",arrowprops=dict(arrowstyle="-",color="#666666",lw=0.6))
ax.legend(frameon=False,fontsize=7.5,loc="upper left",bbox_to_anchor=(0.0,0.93))
fig.tight_layout(); fig.savefig(OUT+"feedback_map_es.pdf",bbox_inches="tight")
print("ok", len(miss))
