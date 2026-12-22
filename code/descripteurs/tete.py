"""Tête odeur -> descripteurs musicaux (ridge), validée sur Mesz en leave-one-aroma-out, puis score combiné
cos(z_odeur, z_musique) - beta * ||d_musique - tete(odeur)|| testé sans retouche sur les paires des pubs.

Sur deepeirb, dans code/descripteurs/ (env odeur, après audio_desc.py mesz et pubs) :
  nice -n 19 conda run -n odeur python tete.py   -> resultats/descripteurs/*.json, *.csv, *.png
                                                    + resultats/modele_final/tete_desc.npz

Entrées de la tête pour un arôme (variantes) :
  z            : z texte (« sensory: <nom> ») du modèle final, centré (moyenne des matières) et normalisé
  c            : logit Fresh + V + A prédits depuis le texte (3 nombres)
  chaud_texte  : axe frais/chaud du panel *prédit depuis z* (ridge, sans l'arôme tenu à part) -> utilisable pour
                 une nouvelle odeur
  chaud_panel  : note frais/chaud du panel de l'arôme lui-même : ORACLE, pas disponible pour une nouvelle odeur
Cible : descripteurs audio standardisés (sur les 280), moyennés sur les 14 improvisations de l'arôme.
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


mt = module("mesz_tester", f"{ICI}/../mesz/tester.py")
pt = module("pubs_tester", f"{ICI}/../pubs/tester.py")
from modele import charger_modele, choisir_gpu

B = mt.B
SORTIE = f"{B}/resultats/descripteurs"
os.makedirs(SORTIE, exist_ok=True)
NOMS = ["log_centroide", "onsets_par_s", "rms_db", "log_rolloff", "log_largeur", "hauteur_midi"]
ALPHAS = [0.01, 0.1, 1, 10, 100]
BETAS = [0, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 3]
INTERCEPT = False  # cf. fit_ridge
VALIDES = ["z", "c", "fresh", "chaud_texte"]  # variantes utilisables pour une nouvelle odeur


def fit_ridge(X, Y, a, centre_y=True):
    """Ridge (forme duale), entrées standardisées sur l'entraînement. Renvoie (fonction de prédiction, paramètres).
    centre_y=False : pas d'intercept appris, la référence est la moyenne de toutes les musiques (0 après
    standardisation, sans étiquette). Avec intercept appris, en LOAO, la moyenne des 19 autres arômes vaut
    -y_a/19 : la prédiction est anti-corrélée à la vérité (artefact connu du leave-one-out)."""
    mx, sx, my = X.mean(0), X.std(0) + 1e-6, (Y.mean(0) if centre_y else np.zeros(Y.shape[1]))
    Xs = (X - mx) / sx
    W = Xs.T @ np.linalg.solve(Xs @ Xs.T + a * np.eye(len(X)), Y - my)
    return (lambda Xn: ((Xn - mx) / sx) @ W + my), {"mx": mx, "sx": sx, "my": my, "W": W, "alpha": a}


def ridge(X, Y, centre_y=True):
    """alpha choisi par leave-one-out interne sur l'entraînement seulement."""
    err = []
    for a in ALPHAS:
        e = 0
        for i in range(len(X)):
            m = np.arange(len(X)) != i
            e += ((fit_ridge(X[m], Y[m], a, centre_y)[0](X[[i]]) - Y[[i]]) ** 2).sum()
        err.append(e)
    return fit_ridge(X, Y, ALPHAS[int(np.argmin(err))], centre_y)


def predire(var, E, Y, tr, te):
    """Descripteurs prédits pour les arômes `te` par une tête entraînée sur les arômes `tr` seulement."""
    if var in ("z", "c", "fresh", "chaud_panel"):
        X = E[var] if var != "chaud_panel" else E["chaud"][:, None]
        return ridge(X[tr], Y[tr], INTERCEPT)[0](X[te])
    # chaud_texte : 1) z -> chaud (prédictions LOO internes pour l'entraînement, pour ne pas apprendre sur des
    # valeurs ajustées), 2) chaud prédit -> descripteurs
    h_tr = np.array([ridge(E["z"][np.setdiff1d(tr, [i])], E["chaud"][np.setdiff1d(tr, [i]), None])[0](E["z"][[i]])[0, 0]
                     for i in tr])
    h_te = ridge(E["z"][tr], E["chaud"][tr, None])[0](E["z"][te])
    return ridge(h_tr[:, None], Y[tr], INTERCEPT)[0](h_te)


def loao(var, E, Y):
    """P[a] : prédiction de l'arôme a par une tête qui ne l'a pas vu (plein LOAO, comme demandé).
    P2[a, j] : prédiction de j par une tête qui n'a vu ni a ni j (contrôle plus strict : quand on classe une
    improvisation de l'arôme a, aucune prédiction n'a vu ses données)."""
    n = len(Y)
    P = np.stack([predire(var, E, Y, np.setdiff1d(np.arange(n), [a]), [a])[0] for a in range(n)])
    P2 = np.zeros((n, n, Y.shape[1]))
    for a in range(n):
        for j in range(n):
            P2[a, j] = P[a] if j == a else predire(var, E, Y, np.setdiff1d(np.arange(n), [a, j]), [j])[0]
    return P, P2


def distances(d, lab, P, P2=None):
    """d : 280 x k descripteurs ; renvoie 280 x 20 distances aux descripteurs prédits de chaque arôme."""
    if P2 is None:
        return np.sqrt(((d[:, None] - P[None]) ** 2).sum(-1))
    return np.sqrt(((d[:, None] - P2[lab]) ** 2).sum(-1))


def rangs_moyens(S, lab):
    Rg = 1 + (S > S[np.arange(len(S)), lab][:, None]).sum(1)
    return Rg.mean()


def beta_loao(cos, dist, lab):
    """beta choisi sans l'arôme tenu à part (sur les 19 autres), appliqué à ses improvisations."""
    S = np.zeros_like(cos)
    choix = []
    for a in range(cos.shape[1]):
        m = lab != a
        b = BETAS[int(np.argmin([rangs_moyens(cos[m] - b * dist[m], lab[m]) for b in BETAS]))]
        choix.append(b)
        S[~m] = cos[~m] - b * dist[~m]
    b_tout = BETAS[int(np.argmin([rangs_moyens(cos - b * dist, lab) for b in BETAS]))]
    return S, choix, b_tout


@torch.no_grad()
def entrees_texte(mod, zbrut, moy):
    """z brut -> z centré normalisé, et c (logit Fresh, V, A)."""
    zc = torch.nn.functional.normalize(zbrut - moy, dim=-1).cpu().numpy()
    c = mod.c(zbrut).cpu().numpy()
    return zc, c


def main():
    device = choisir_gpu()
    R = {}
    # ---------- Mesz : descripteurs, vérification contre le MIDI
    ids, A, lab, pian = mt.charger_audio()
    d = pd.read_csv(f"{mt.D}/desc.csv").set_index("id").loc[ids]
    st = pd.read_csv(f"{mt.D}/midi_stats.csv").set_index("id").loc[ids]
    print("descripteurs manquants :", int(d.isna().sum().sum()))
    d = d.fillna(d.mean())
    verif = []
    for x, y in [("log_centroide", "hauteur_moy"), ("hauteur_midi", "hauteur_moy"), ("onsets_par_s", "notes_par_s"),
                 ("onsets_par_s", "n_notes"), ("rms_db", "velocite_moy"), ("log_rolloff", "hauteur_moy")]:
        r, p = spearmanr(d[x], st[y])
        verif.append({"descripteur": x, "midi": y, "rho_impros": round(float(r), 3), "p": float(p)})
    P_ = mt.panel()
    dm = d.assign(a=lab).groupby("a").mean().values  # moyennes par arôme (brutes)
    for j, x in enumerate(NOMS):
        r, p = spearmanr(dm[:, j], P_["chaud"].values)
        verif.append({"descripteur": f"{x} (moyenne par arôme)", "midi": "panel Fresco-Cálido", "rho_impros": round(float(r), 3),
                      "p": float(p)})
    R["verification"] = verif
    print(pd.DataFrame(verif).to_string())

    D = d[NOMS].values
    mu, sd = D.mean(0), D.std(0)
    Ds = (D - mu) / sd
    Y = np.stack([Ds[lab == a].mean(0) for a in range(20)])
    # variante : style du pianiste retiré (pas disponible pour une musique quelconque : contrôle seulement)
    Dp = Ds - np.stack([Ds[pian == q].mean(0) for q in pian])

    # ---------- côté odeur : z texte (a), c
    ta, _, _ = mt.textes(P_)
    Eb = {"a": mt.bge(ta, device)}
    Zt, fam = mt.z_tout(f"{B}/resultats/modele_final", Eb, A, device)
    za, _ = Zt["audio"]
    zt, ct = Zt["a"]
    i_fresh = fam.index("Fresh")
    E = {"z": zt, "c": np.c_[ct[:, i_fresh], mt.sig(ct[:, 21:23])], "fresh": ct[:, [i_fresh]],
         "chaud": P_["chaud"].values.astype(float)}
    r_f = spearmanr(ct[:, i_fresh], P_["chaud"].values)
    R["fresh_texte_vs_panel_chaud"] = {"rho": round(float(r_f[0]), 3), "p": float(r_f[1])}
    print("logit Fresh (texte) contre Fresco-Cálido du panel :", R["fresh_texte_vs_panel_chaud"])
    cos = za @ zt.T

    # ---------- LOAO
    lignes, Pmem, combi = [], {}, []
    base = mt.mesures(cos, lab, pian)
    lignes.append({"variante": "étape 8 : cos z (a)", "descripteurs": "-", **base})
    global INTERCEPT
    for INTERCEPT in [True, False]:
      for var in VALIDES + ["chaud_panel"]:
        P, P2 = loao(var, E, Y)
        Pmem[var] = P
        rho = [round(float(spearmanr(P[:, j], Y[:, j])[0]), 3) for j in range(len(NOMS))]
        for nom_d, X in [("6 desc", Ds), ("6 desc, pianiste retiré", Dp)]:
            for strict in [False, True]:
                dist = distances(X, lab, P, P2 if strict else None)
                m = mt.mesures(-dist, lab, pian)
                lignes.append({"variante": var + (" (oracle)" if var == "chaud_panel" else ""), "intercept_appris": INTERCEPT,
                               "descripteurs": nom_d, "strict_l2o": strict, **m, **{f"rho_{n}": r for n, r in zip(NOMS, rho)}})
                print(lignes[-1], flush=True)
        if INTERCEPT:
            continue
        # score combiné, beta en LOAO (descripteurs bruts, plein LOAO)
        dist = distances(Ds, lab, P)
        S, choix, b_tout = beta_loao(cos, dist, lab)
        m = mt.mesures(S, lab, pian)
        combi.append({"variante": var, "beta_par_pli": choix, "beta_tout": b_tout, **m})
        print("combiné", combi[-1], flush=True)
    INTERCEPT = False
    R["mesz_loao"] = lignes
    R["mesz_combine"] = combi
    pd.DataFrame(lignes).to_csv(f"{SORTIE}/mesz_loao.csv", index=False)

    # variante retenue : meilleure valide au rang moyen (descripteurs bruts, plein LOAO) ; beta sur tout Mesz
    ok = [l for l in lignes if l["variante"] in VALIDES and l["descripteurs"] == "6 desc" and not l["strict_l2o"]
          and not l["intercept_appris"]]
    var = min(ok, key=lambda l: l["rang_moyen"])["variante"]
    beta = [c for c in combi if c["variante"] == var][0]["beta_tout"]
    R["retenu"] = {"variante": var, "beta": beta}
    print("retenu :", var, "beta", beta)
    pd.DataFrame({"arome": [mt.AROMES[n][1] for n in mt.NUM],
                  **{f"vrai_{n}": Y[:, j].round(3) for j, n in enumerate(NOMS)},
                  **{f"predit_{n}": Pmem[var][:, j].round(3) for j, n in enumerate(NOMS)}}).to_csv(
        f"{SORTIE}/mesz_par_arome.csv", index=False)
    figure(Y, Pmem[var], [mt.AROMES[n][1] for n in mt.NUM], var, "predit_vs_vrai.png")
    figure(Y, Pmem["chaud_panel"], [mt.AROMES[n][1] for n in mt.NUM], "chaud_panel, ORACLE", "predit_vs_vrai_oracle.png")

    # ---------- tête finale (20 arômes) et paires des pubs, sans retouche
    mod, _ = charger_modele(f"{B}/resultats/modele_final", device)
    tete = final(var, E, Y)
    p, parfums, chansons, T, Ap, _ = pt.charger_paires()
    zp, zap, va_p, va_a = pt.z_centres(f"{B}/resultats/modele_final", T, Ap, device)
    import donnees
    Dn, X = donnees.charger()
    t_ids = np.array(donnees.lire_vecteurs("texte_bge")[1])
    r = np.where(np.char.startswith(t_ids, "PARFUM-"))[0]
    with torch.no_grad():
        moy_p = torch.cat([mod.encoder("texte", torch.as_tensor(np.array(X["texte"][r[i:i + 8192]]), device=device).float())
                           for i in range(0, len(r), 8192)]).mean(0)
        zb = mod.encoder("texte", torch.as_tensor(T, device=device))
    zpc, cp = entrees_texte(mod, zb, moy_p)
    Ep = {"z": zpc, "c": np.c_[cp[:, i_fresh], mt.sig(cp[:, 21:23])], "fresh": cp[:, [i_fresh]]}
    Pp = tete["predire"](Ep)
    dp = pd.read_csv(f"{pt.D}/desc.csv").set_index("id").loc[chansons][NOMS]
    print("pubs : descripteurs manquants", int(dp.isna().sum().sum()))
    dp = dp.fillna(dp.mean()).values
    dps = (dp - dp.mean(0)) / dp.std(0)
    distp = np.sqrt(((Pp[:, None] - dps[None]) ** 2).sum(-1))  # parfums x chansons
    Sz = zp @ zap.T
    pubs = {"z (étape 7)": pt.tout_mesurer(Sz, p), "V/A seule (étape 7)": pt.tout_mesurer(pt.sim_va(va_p, va_a), p),
            "descripteurs seuls": pt.tout_mesurer(-distp, p),
            f"combiné beta={beta}": pt.tout_mesurer(Sz - beta * distp, p)}
    for b in BETAS[1:]:  # pour information seulement (beta n'est PAS choisi ici)
        pubs[f"info beta={b}"] = pt.tout_mesurer(Sz - b * distp, p)
    R["pubs"] = pubs
    for k, v in pubs.items():
        print(k, v["parfum->chanson"]["rang_median"], v["parfum->chanson"]["rang_moyen_centile"], v["permutation"]["p"])
    np.savez(f"{B}/resultats/modele_final/tete_desc.npz", variante=var, beta=beta, noms=np.array(NOMS),
             i_fresh=i_fresh, **{k: v for k, v in tete["params"].items()})
    json.dump(R, open(f"{SORTIE}/resultats.json", "w"), indent=1, ensure_ascii=False, default=float)


def final(var, E, Y):
    """Tête entraînée sur les 20 arômes ; paramètres pour requete.py (z centré ou c -> descripteurs standardisés)."""
    if var in ("z", "c", "fresh"):
        f, prm = ridge(E[var], Y, INTERCEPT)
        return {"predire": lambda Ex: f(Ex[var]), "params": prm}
    f1, prm1 = ridge(E["z"], E["chaud"][:, None])  # z -> chaud ; puis chaud (LOO) -> descripteurs
    n = len(Y)
    h = np.array([ridge(E["z"][np.arange(n) != i], E["chaud"][np.arange(n) != i, None])[0](E["z"][[i]])[0, 0] for i in range(n)])
    f2, prm2 = ridge(h[:, None], Y, INTERCEPT)
    prm = {**{k + "_1": v for k, v in prm1.items()}, **{k + "_2": v for k, v in prm2.items()}}
    return {"predire": lambda Ex: f2(f1(Ex["z"])), "params": prm}


def figure(Y, P, noms, var, fichier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    for j, ax in enumerate(axs.ravel()):
        ax.axhline(0, color="#cccccc", lw=0.8)
        ax.axvline(0, color="#cccccc", lw=0.8)
        ax.scatter(Y[:, j], P[:, j], s=22, color="#2a78d6")
        for k, n in enumerate(noms):
            ax.annotate(n[:12], (Y[k, j], P[k, j]), fontsize=6.5, color="#444444", xytext=(2, 2), textcoords="offset points")
        r = spearmanr(Y[:, j], P[:, j])[0]
        ax.set_title(f"{NOMS[j]} : ρ = {r:.2f}", fontsize=10)
        ax.set_xlabel("vrai (moyenne des 14 improvisations, standardisé)", fontsize=8)
        ax.set_ylabel("prédit depuis le texte (LOAO)", fontsize=8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    fig.suptitle(f"Mesz : descripteurs prédits contre vrais par arôme (tête « {var} », leave-one-aroma-out)")
    fig.tight_layout()
    fig.savefig(f"{SORTIE}/{fichier}", dpi=130)


if __name__ == "__main__":
    main()
