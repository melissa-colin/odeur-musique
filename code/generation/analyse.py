"""Étape 10, tâche 3 (analyse, env conda `desc`) : la musique générée suit-elle la correspondance humaine ?

Descripteurs de chaque extrait généré (audio_desc.py : hauteur piptrack, centroïde), moyenne par requête et par
variante (sans / regle / forte). Mesz : Spearman de la moyenne par arôme contre Fresco-Cálido du panel (lu ICI
seulement, pour l'évaluation ; repère humain : -0,58 sur l'audio rendu) ; p par permutation. Hors Mesz : hauteur des
requêtes « fraîches » contre « chaudes » (classes fixées a priori).

Sur deepeirb, depuis code/generation/ : conda run -n desc python -u analyse.py
  -> resultats/generation_hauteur/{descripteurs.csv, resultats.json, hors_mesz.csv, hauteur_generee.png,
     mesz_generation_par_arome_NE_PAS_POUSSER.csv}
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ICI}/../descripteurs")
import audio_desc as ad

B = ad.B
SORTIE = f"{B}/resultats/generation_hauteur"
VARS = ["sans", "regle", "registre", "forte"]
NPERM = 10000
COLS = {"Fresco-Cálido (-4/4)": "chaud"}
NUM = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]  # = mesz/tester.py


def panel_chaud():
    p = pd.read_csv(f"{B}/data/mesz/Evaluaciones_aromas_2019_alineadas.csv", encoding="utf-8-sig")
    return p.groupby("Código aroma")["Fresco-Cálido (-4/4)"].mean().loc[NUM].values


def perm_p(x, y, rng):
    """p bilatéral par permutation pour le Spearman."""
    r = spearmanr(x, y)[0]
    perm = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(NPERM)])
    return float((np.sum(np.abs(perm) >= abs(r)) + 1) / (NPERM + 1))


def main():
    req = json.load(open(f"{SORTIE}/requetes.json"))
    fichiers = sorted(f for f in os.listdir(f"{SORTIE}/wav") if f.endswith(".wav"))
    taches = [(f[:-4], f"{SORTIE}/wav/{f}", [0.0]) for f in fichiers]
    out = ad.lancer(taches, nproc=16)
    d = pd.DataFrame([out[i] if out.get(i) is not None else [np.nan] * len(ad.NOMS) for i, _, _ in taches],
                     columns=ad.NOMS)
    d.insert(0, "fichier", [i for i, _, _ in taches])
    d["requete"] = d["fichier"].str.rsplit("_", n=2).str[0]
    d["variante"] = d["fichier"].str.rsplit("_", n=2).str[1]
    print("extraits sans descripteurs :", int(d["hauteur_midi"].isna().sum()))
    m = d.groupby(["requete", "variante"])[["hauteur_midi", "log_centroide"]].mean().unstack("variante")
    R = {"n_extraits": len(d), "repere_humain_rho_hauteur_audio": -0.58, "repere_humain_rho_hauteur_midi": -0.63}
    rng = np.random.default_rng(0)

    # ---------- Mesz
    mz = [r for r in req if r["groupe"] == "mesz"]
    chaud = panel_chaud()
    ids = [r["id"] for r in mz]
    R["mesz"] = {}
    for v in VARS:
        for desc in ["hauteur_midi", "log_centroide"]:
            y = m.loc[ids, (desc, v)].values
            R["mesz"][f"{v} / {desc}"] = {"rho_vs_panel_chaud": round(float(spearmanr(chaud, y)[0]), 3),
                                          "p_perm": perm_p(chaud, y, rng)}
    sc = np.array([r["score"] for r in mz])
    R["mesz_score_regle_vs_panel_chaud"] = {"rho": round(float(spearmanr(sc, chaud)[0]), 3), "p_perm": perm_p(sc, chaud, rng)}
    for v in VARS[1:]:  # effet propre de la règle : écart de hauteur (variante - sans) contre le score
        dh = m.loc[ids, ("hauteur_midi", v)].values - m.loc[ids, ("hauteur_midi", "sans")].values
        R[f"mesz_effet_{v}"] = {"rho_ecart_hauteur_vs_score": round(float(spearmanr(sc, dh)[0]), 3),
                                "p_perm": perm_p(sc, dh, rng)}
    print(json.dumps(R["mesz"], indent=1), R["mesz_score_regle_vs_panel_chaud"])

    # ---------- hors Mesz
    hz = [r for r in req if r["groupe"] == "hors"]
    lignes = []
    for r in hz:
        l = {"requete": r["texte"], "attendu": r["attendu"], "score": r["score"]}
        for v in VARS:
            l[f"hauteur_{v}"] = round(float(m.loc[r["id"], ("hauteur_midi", v)]), 2)
            l[f"centroide_{v}"] = round(float(m.loc[r["id"], ("log_centroide", v)]), 3)
        lignes.append(l)
    H = pd.DataFrame(lignes)
    H.to_csv(f"{SORTIE}/hors_mesz.csv", index=False)
    print(H.to_string())
    R["hors_mesz"] = {}
    fr, chd = H[H.attendu == "frais"], H[H.attendu == "chaud"]
    for v in VARS:
        a, b = fr[f"hauteur_{v}"].values, chd[f"hauteur_{v}"].values
        R["hors_mesz"][v] = {"hauteur_frais": round(float(a.mean()), 2), "hauteur_chaud": round(float(b.mean()), 2),
                             "ecart_frais_moins_chaud": round(float(a.mean() - b.mean()), 2),
                             "p_mannwhitney_unilateral": float(mannwhitneyu(a, b, alternative="greater").pvalue),
                             "rho_score_vs_hauteur_11_requetes": round(float(spearmanr(H.score, H[f"hauteur_{v}"])[0]), 3)}
    R["hors_mesz_classe_vs_score"] = {"frais_score_moyen": round(float(fr.score.mean()), 2),
                                      "chaud_score_moyen": round(float(chd.score.mean()), 2)}
    print(json.dumps(R["hors_mesz"], indent=1))
    d.to_csv(f"{SORTIE}/descripteurs.csv", index=False)
    pd.DataFrame({"arome": [r["texte"] for r in mz], "panel_chaud": chaud.round(3), "score_regle": sc,
                  **{f"hauteur_{v}": m.loc[ids, ("hauteur_midi", v)].values.round(2) for v in VARS}}).to_csv(
        f"{SORTIE}/mesz_generation_par_arome_NE_PAS_POUSSER.csv", index=False)
    json.dump(R, open(f"{SORTIE}/resultats.json", "w"), indent=1, ensure_ascii=False)
    figure(chaud, m, ids, [r["texte"].replace("sensory: ", "") for r in mz], R)


def figure(chaud, m, ids, noms, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titres = {"sans": "sans règle", "regle": "règle simple", "registre": "règle « registre »",
              "forte": "règle forte (instruments)"}
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8), sharey=True)
    for ax, v in zip(axs, VARS):
        y = m.loc[ids, ("hauteur_midi", v)].values
        ax.scatter(chaud, y, s=26, color="#2a78d6" if v == "sans" else "#d6562a")
        for x_, y_, n in zip(chaud, y, noms):
            ax.annotate(n[:14], (x_, y_), fontsize=6.5, color="#444444", xytext=(2, 2), textcoords="offset points")
        k = R["mesz"][f"{v} / hauteur_midi"]
        ax.set_title(f"{titres[v]} : ρ = {k['rho_vs_panel_chaud']:.2f} (p = {k['p_perm']:.3f})", fontsize=10)
        ax.set_xlabel("Fresco-Cálido du panel Mesz (− frais, + chaud)", fontsize=9)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("hauteur moyenne générée (MIDI, piptrack ; 3 × 8 s)", fontsize=9)
    fig.suptitle("MusicGen : hauteur générée par arôme contre frais/chaud du panel (humains, audio rendu : ρ = −0,58)")
    fig.tight_layout()
    fig.savefig(f"{SORTIE}/hauteur_generee.png", dpi=130)


if __name__ == "__main__":
    main()
