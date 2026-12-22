"""Figures du test « le texte fait le pont » (à lancer là où matplotlib est installé, ex. en local).

Usage : python figures.py <dossier resultats/test_mots>  (lit va_points.csv, diatonic.json ; écrit fig_*.png)
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # palette catégorielle validée (ordre fixe)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def rangs(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    return r


def spearman(a, b):
    return np.corrcoef(rangs(a), rangs(b))[0, 1]


# --- Figure 1 : valence humaine vs valence moyenne des 5 parfums voisins -------------------------
rows = list(csv.DictReader(open(D / "va_points.csv")))
sources = ["MERGE", "DEAM", "PMEMO", "SOUNDTRACKS"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=False)
for ax, var, titre in zip(axes, ["texte complet", "texte complet, vecteurs centrés"],
                          ["Cosinus brut", "Vecteurs centrés (moins de « hubs »)"]):
    sub = [r for r in rows if r["variante"] == var]
    for c, s in zip(SERIES, sources):
        pts = [r for r in sub if r["source"] == s]
        x = np.array([float(r["v_h"]) for r in pts])
        y = np.array([float(r["v_vois"]) for r in pts])
        rho = spearman(x, y)
        ax.scatter(x, y, s=9, alpha=0.45, color=c, edgecolors="none", label=f"{s} (n={len(pts)}, ρ={rho:+.2f})")
    xa = np.array([float(r["v_h"]) for r in sub])
    ya = np.array([float(r["v_vois"]) for r in sub])
    ax.set_title(f"{titre} — ρ total = {spearman(xa, ya):+.2f}", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("valence humaine de la musique (0–1)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("valence moyenne des 5 parfums voisins\n(lexique NRC-VAD)")
leg = axes[1].legend(loc="lower right", fontsize=8, frameon=False, markerscale=1.8)
for t in leg.get_texts():
    t.set_color(INK)
fig.suptitle("Test A : la valence des parfums voisins suit-elle la valence humaine de la musique ?",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(D / "fig_valence_voisins.png", dpi=150)
plt.close(fig)

# --- Figure 2 : Diatonic, votes exp. 2 vs prédiction (k=5, mots exp. 1) ---------------------------
dj = json.load(open(D / "diatonic.json"))
var = dj["variantes"]["mots exp.1 (30 plus fréquents) | k=5"]
fam = dj["familles"]
fig, axes = plt.subplots(1, 7, figsize=(13, 3.6), sharey=True)
xx = np.arange(len(fam))
for ax, m in zip(axes, var["modes"]):
    v = [m["votes"][f] for f in fam]
    p = [m["prediction"][f] for f in fam]
    ax.bar(xx - 0.2, v, 0.38, color=SERIES[0], label="votes des participants (exp. 2)")
    ax.bar(xx + 0.2, p, 0.38, color=SERIES[1], label="prédiction (5 parfums voisins)")
    ax.set_xticks(xx, ["Floral", "Fresh", "Orient.", "Woody"], rotation=45, fontsize=8)
    ok = "oui" if m["top1_ok"] else "non"
    ax.set_title(f"{m['mode']}\nr={m['pearson']:+.2f}, top-1 {ok}", fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("part des voix")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9)
fig.suptitle("Test B (Diatonic) : familles votées vs familles des parfums voisins du texte du mode",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(D / "fig_diatonic.png", dpi=150)
plt.close(fig)
print("figures écrites dans", D)
