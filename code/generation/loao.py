"""Étape 10, tâche 1 : test AGRÉGÉ au niveau arôme (n = 20), leave-one-aroma-out strict.

Pour chaque arôme, un score « frais » prédit depuis son texte seul (« sensory: <nom anglais> ») est comparé à la
hauteur moyenne réelle de ses 14 improvisations (audio rendu : piptrack ; et MIDI). Ce n'est PAS un test par
improvisation (cf. étapes 8-9 : là, rien ne marche) : c'est le niveau où la correspondance humaine existe.

Prédicteurs (orientés pour que « + » = plus frais = attendu plus aigu) :
  regle      : score familles (FRAIS - CHAUD) de requete.py, standardisé sur les odeurs de la démo. Aucun
               paramètre appris sur Mesz : le LOAO est strict par construction.
  fresh      : logit Fresh seul (aucun paramètre appris).
  ridge_z    : - (frais/chaud du panel prédit depuis z par ridge, entraînée sur les 19 autres arômes).
  tete_desc  : hauteur prédite par la tête chaud_texte de l'étape 9 (tete.predire, LOAO, sans intercept).
  panel      : - Fresco-Cálido du panel : ORACLE humain, repère seulement.
Mesures : Spearman et p par permutation (10 000) ; appariement par rangs des 20 moyennes (rang de l'arôme parmi
20, hasard 10,5).

Sur deepeirb, depuis code/generation/ : conda run -n odeur python -u loao.py -> resultats/generation_hauteur/loao.json
"""
import os
import sys
import json
import importlib.util
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ICI}/../modele")


def module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


tete = module("tete", f"{ICI}/../descripteurs/tete.py")  # charge aussi mesz/tester.py
mt = tete.mt
from modele import choisir_gpu

B = mt.B
SORTIE = f"{B}/resultats/generation_hauteur"
os.makedirs(SORTIE, exist_ok=True)
FRAIS = ["Fresh", "Citrus", "Green", "Aquatic"]  # = requete.py
CHAUD = ["Woody", "Oriental", "Gourmand", "Resinous", "Smoky", "Leathery"]
NPERM = 10000


def rang_appariement(p, y):
    """Appariement des 20 moyennes par rangs : S[a, j] = -|rang(p_a) - rang(y_j)| ; rang de l'arôme a parmi les 20
    (égalités comptées pour moitié)."""
    rp, ry = pd.Series(p).rank().values, pd.Series(y).rank().values
    S = -np.abs(rp[:, None] - ry[None])
    d = np.diag(S)[:, None]
    return 1 + (S > d).sum(1) + 0.5 * ((S == d).sum(1) - 1)


def tester(p, y, rng):
    r = spearmanr(p, y)[0]
    rg = rang_appariement(p, y).mean()
    perm_r, perm_g = [], []
    for _ in range(NPERM):
        yy = rng.permutation(y)
        perm_r.append(spearmanr(p, yy)[0])
        perm_g.append(rang_appariement(p, yy).mean())
    return {"rho": round(float(r), 3), "p_perm_unilateral": float((np.sum(np.array(perm_r) >= r) + 1) / (NPERM + 1)),
            "rang_moyen_appariement": round(float(rg), 2),
            "p_perm_rang": float((np.sum(np.array(perm_g) <= rg) + 1) / (NPERM + 1))}


def main():
    device = choisir_gpu()
    ids, A, lab, pian = mt.charger_audio()
    P_ = mt.panel()
    d = pd.read_csv(f"{mt.D}/desc.csv").set_index("id").loc[ids]
    d = d.fillna(d.mean())
    st = pd.read_csv(f"{mt.D}/midi_stats.csv").set_index("id").loc[ids]
    h_audio = np.array([d["hauteur_midi"].values[lab == a].mean() for a in range(20)])
    h_midi = np.array([st["hauteur_moy"].values[lab == a].mean() for a in range(20)])

    ta, _, _ = mt.textes(P_)
    Zt, fam = mt.z_tout(f"{B}/resultats/modele_final", {"a": mt.bge(ta, device)}, A, device)
    zt, ct = Zt["a"]  # z centré (matières), logits de c
    V = np.load(f"{B}/resultats/demo/vecteurs_odeurs.npz")
    q = np.clip(V["c"].astype(np.float32), 1e-4, 1 - 1e-4)
    Lo = np.log(q / (1 - q))
    f, ch = [fam.index(n) for n in FRAIS], [fam.index(n) for n in CHAUD]
    s = lambda L: L[..., f].sum(-1) - L[..., ch].sum(-1)
    regle = (s(ct) - s(Lo).mean()) / s(Lo).std()

    chaud = P_["chaud"].values.astype(float)
    n = 20
    ridge_z = np.array([-tete.ridge(zt[np.arange(n) != a], chaud[np.arange(n) != a, None])[0](zt[[a]])[0, 0]
                        for a in range(n)])
    # tête de l'étape 9 (chaud_texte), cible = descripteurs standardisés moyennés par arôme ; colonne hauteur
    NOMS = tete.NOMS
    D = d[NOMS].values
    Ds = (D - D.mean(0)) / D.std(0)
    Y = np.stack([Ds[lab == a].mean(0) for a in range(n)])
    E = {"z": zt, "chaud": chaud}
    jh = NOMS.index("hauteur_midi")
    tete_h = np.array([tete.predire("chaud_texte", E, Y, np.setdiff1d(np.arange(n), [a]), [a])[0][jh] for a in range(n)])

    preds = {"regle": regle, "fresh": ct[:, fam.index("Fresh")], "ridge_z": ridge_z, "tete_desc": tete_h,
             "panel (oracle)": -chaud}
    R = {"n_aromes": n, "nperm": NPERM, "hasard_rang": 10.5, "resultats": []}
    rng = np.random.default_rng(0)
    for nom, p in preds.items():
        for cible, y in [("hauteur audio (piptrack)", h_audio), ("hauteur MIDI", h_midi)]:
            ligne = {"predicteur": nom, "cible": cible, **tester(p, y, rng)}
            R["resultats"].append(ligne)
            print(ligne, flush=True)
    R["regle_vs_panel_frais"] = round(float(spearmanr(regle, -chaud)[0]), 3)
    print("règle contre frais du panel (-Fresco-Cálido) :", R["regle_vs_panel_frais"])
    json.dump(R, open(f"{SORTIE}/loao.json", "w"), indent=1, ensure_ascii=False)
    # par arôme : données Mesz agrégées, à garder hors de HF
    pd.DataFrame({"arome": [mt.AROMES[k][1] for k in mt.NUM], "score_regle": regle.round(3),
                  "panel_chaud": chaud.round(3), "hauteur_audio": h_audio.round(3), "hauteur_midi": h_midi.round(3)}
                 ).to_csv(f"{SORTIE}/mesz_par_arome_NE_PAS_POUSSER.csv", index=False)


if __name__ == "__main__":
    main()
