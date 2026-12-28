"""Rebuild the README chart after running analyze.py. Requires matplotlib."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FixedLocator, ScalarFormatter

here = Path(__file__).resolve().parent
with (here.parent / "outputs" / "depth_means.csv").open() as f:
    rows = {r["model"]:r for r in csv.DictReader(f)}
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.45), sharey=True)
fig.subplots_adjust(left=.085, right=.968, bottom=.205, top=.716, wspace=.18)
ink, note = "#112E42", "#425F71"
fig.patch.set_facecolor("white")
for ax, key, x, title, xlabel in zip(
        axes, ["T","L"], [[8,16,32,48,64,96,128],[8,16,24,32]],
        ["Same 8 moves, more loops", "More moves, equally many loops"],
        ["Loops at evaluation (log scale)", "Moves in the sequence"]):
    ax.set_title(title, loc="left", pad=13, fontsize=14, weight="bold", color=ink)
    if key=="T":
        ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.set_ylim(-.035,1.04)
    ax.yaxis.set_major_locator(FixedLocator([0,.25,.5,.75,1]))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(axis="both", length=0, pad=7, labelsize=11, colors=note)
    ax.set_xlabel(xlabel, labelpad=9, fontsize=11, color=note)
    ax.grid(axis="y",color="#DCE6E9",linewidth=.8)
    ax.spines[:].set_visible(False)
    for model,label,col,mark,style in [
        ("rot_cap_pi8","Capped rotation","#007566","o","-"),
        ("diag","Diagonal decay","#B14F22","s","--")]:
        y=[float(rows[model][key+str(t)]) for t in x]
        ax.plot(x,y,color=col,label=label,marker=mark,linestyle=style,markersize=6,linewidth=2.5)
fig.text(.085,.919,"Final-answer accuracy",weight="bold",color=ink,fontsize=15)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.977,.99),
           frameon=False,ncol=2,fontsize=11,labelcolor=ink)
fig.savefig(here/"depth-and-length.png",dpi=175,facecolor="white")
