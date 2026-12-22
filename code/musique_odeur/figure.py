"""Figure de l'étape 11 : avant (gris) / après la règle (bleu), avec le hasard. Env dev : python figure.py"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../resultats/musique_vers_odeur"))
m = json.load(open(f"{D}/mesz_arome.json"))
g = json.load(open(f"{D}/generees_demo.json"))["tous"]
c = json.load(open(f"{D}/coherence_demo.json"))
AV, AP, TXT = "#9a9a94", "#2a78d6", "#3d3d3a"
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
panneaux = [
    ("Mesz, 20 arômes : rang du bon arôme\n(plus bas = mieux ; LOAO)",
     ["avant", "hauteur\nglobale", "hauteur\nsur les 20"],
     [m["avant"]["rang_moyen"], m["global (a priori)"]["loao"]["rang_moyen"],
      m["standardisée sur les 20 (secondaire)"]["loao"]["rang_moyen"]], 10.5, "hasard 10,5"),
    ("10 musiques générées : voisins\ndu bon côté frais / chaud",
     ["score frais\n(c)", "familles\nParfumo"],
     None, 0.5, "hasard 0,5"),
    ("2 000 musiques de la démo :\nρ hauteur ↔ fraîcheur Parfumo des voisins",
     ["avant", "après"],
     [c["avant"]["rho_hauteur_vs_fraicheur_parfumo_voisins"], c["apres"]["rho_hauteur_vs_fraicheur_parfumo_voisins"]],
     0, "hasard 0"),
]
for a, (titre, noms, val, h, lh) in zip(ax, panneaux):
    if val is None:  # panneau apparié avant / après
        x = range(len(noms))
        av = [g["sans_regle"]["taux_score_frais"], g["sans_regle"]["taux_familles_parfumo"]]
        ap = [g["avec_regle"]["taux_score_frais"], g["avec_regle"]["taux_familles_parfumo"]]
        a.bar([i - 0.18 for i in x], av, 0.34, color=AV, label="sans règle")
        a.bar([i + 0.18 for i in x], ap, 0.34, color=AP, label="avec règle")
        for i in x:
            a.text(i - 0.18, av[i] + 0.02, f"{av[i]:.2f}", ha="center", color=TXT, fontsize=9)
            a.text(i + 0.18, ap[i] + 0.02, f"{ap[i]:.2f}", ha="center", color=TXT, fontsize=9)
        a.set_xticks(list(x)); a.set_xticklabels(noms); a.set_ylim(0, 1.05)
        a.legend(frameon=False, fontsize=8, loc="upper left")
    else:
        cols = [AV] + [AP] * (len(val) - 1)
        a.bar(noms, val, 0.55, color=cols)
        for i, v in enumerate(val):
            a.text(i, v + (0.15 if h > 1 else 0.02), f"{v:.2f}", ha="center", color=TXT, fontsize=9)
        if h > 1:
            a.set_ylim(0, 13)
    a.axhline(h, color=TXT, lw=1, ls="--")
    a.text(a.get_xlim()[1], h, lh, ha="right", va="bottom", fontsize=8, color=TXT)
    a.set_title(titre, fontsize=10, color=TXT)
    for s in ["top", "right"]:
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f"{D}/musique_vers_odeur.png", dpi=150)
print(f"{D}/musique_vers_odeur.png")
