"""Étape 11 : musique -> odeur avec la règle inverse (aigu -> frais, grave -> chaud). Évaluations faisables sans
les données brutes de deepeirb (tout est lu dans projet/demo, projet/modele_final et projet/resultats).

Depuis code/musique_odeur/, env conda `dev` sur le PC (torch, transformers, pandas ; pas besoin de librosa) :
  python evaluer.py calibrer     -> PENTE (musiques générées hors Mesz, étape 10)
  python evaluer.py mesz_arome   -> BETA, rangs Mesz au niveau arôme (LOAO), hasard
  python evaluer.py coherence    -> ρ frais/chaud musique <-> parfums voisins, 2 000 musiques de la démo
  python evaluer.py generees     -> taux du bon côté pour les musiques générées de la démo (avec / sans règle)
  python evaluer.py diatonic     -> familles par vote des voisins contre c, Diatonic exp. 2
Sorties : resultats/musique_vers_odeur/ (json agrégés ; les fichiers par arôme Mesz finissent par _NE_PAS_POUSSER).
Les évaluations qui demandent deepeirb (Mesz par improvisation, pubs, V/A humaine, 372 extraits) : deepeirb.py.
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ICI}/../modele")
import regle_musique as R

RACINE = os.path.abspath(f"{ICI}/../..")
BASE = RACINE if os.path.isdir(f"{RACINE}/modele_final") else f"{RACINE}/resultats"  # PC / deepeirb
RES = f"{RACINE}/resultats"
SORTIE = f"{RES}/musique_vers_odeur"
os.makedirs(SORTIE, exist_ok=True)
BETAS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
N_PERM = 10000


def ecrire(nom, d):
    json.dump(d, open(f"{SORTIE}/{nom}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(d, indent=1, ensure_ascii=False))


def odeurs():
    V = np.load(f"{BASE}/demo/vecteurs_odeurs.npz")
    fam = list(V["familles"])
    r = np.where(V["types"] == "parfum")[0]
    Zp = V["z"][r].astype(np.float32)
    sf = R.scores_frais(R.logits_c(V["c"][r, :21]), fam)  # standardisé sur les parfums
    return V, r, Zp, sf, R.familles_parfumo(V["noms"][r], fam), fam


# ------------------------------------------------------------------ calibrer
def calibrer():
    """PENTE : moindres carrés sans constante de (score frais demandé) sur (hauteur standardisée), pour les extraits
    « forte » des 11 requêtes hors Mesz (source distincte de toutes les évaluations musique -> odeur)."""
    g = f"{RES}/generation_hauteur"
    d = pd.read_csv(f"{g}/descripteurs.csv")
    q = {x["id"]: x for x in json.load(open(f"{g}/requetes.json"))}
    d["score"] = [q[i]["score"] for i in d.requete]
    out = {}
    for nom, m in [("hors_mesz_forte", d.requete.str.startswith("hors") & (d.variante == "forte")),
                   ("hors_mesz_sans", d.requete.str.startswith("hors") & (d.variante == "sans")),
                   ("mesz_forte (info)", d.requete.str.startswith("mesz") & (d.variante == "forte"))]:
        x = d[m]
        hz = (x.hauteur_midi.values - R.MU_H) / R.SD_H
        out[nom] = {"n": int(m.sum()), "pente": round(float((hz * x.score).sum() / (hz * hz).sum()), 3),
                    "rho": round(float(spearmanr(hz, x.score)[0]), 3)}
    out["retenue"] = out["hors_mesz_forte"]["pente"]
    ecrire("calibrage", out)


# ------------------------------------------------------------------ Mesz, niveau arôme
def rangs_diag(S):
    return 1 + (S > np.diag(S)[:, None]).sum(1)


def mesz_arome():
    """M[a, j] = cosinus moyen (14 improvisations de l'arôme a) avec le texte « sensory: <arôme j> » (tester.py).
    Règle : M - beta |frais_musique(hauteur moyenne de a) - score_frais(texte j)|. Rien n'est appris sur le panel."""
    M = np.load(f"{RES}/mesz/matrice_modele_final.npy")
    m = pd.read_csv(f"{RES}/generation_hauteur/mesz_par_arome_NE_PAS_POUSSER.csv")
    s = m.score_regle.values  # score_frais du texte de chaque arôme (étape 10)
    h = m.hauteur_audio.values  # hauteur piptrack moyenne des 14 improvisations (audio rendu)
    n = len(s)
    variantes = {"global (a priori)": R.frais_musique(h),  # standardisée sur les musiques de la démo
                 "standardisée sur les 20 (secondaire)": R.PENTE * (h - h.mean()) / h.std()}
    rng = np.random.default_rng(0)
    perms = [rng.permutation(n) for _ in range(N_PERM)]
    out = {"n_aromes": n, "hasard_rang": (n + 1) / 2, "avant": {}, "pas_de_beta": {}}
    r0 = rangs_diag(M)
    # hasard : on attribue les lignes (musiques) aux arômes au hasard ; rang du « bon » arôme = M[p[a], a]
    nul_avant = np.array([(1 + (M[p] > M[p, np.arange(n)][:, None]).sum(1)).mean() for p in perms])
    out["avant"] = {"rang_moyen": round(float(r0.mean()), 2), "top1": int((r0 == 1).sum()), "top3": int((r0 <= 3).sum()),
                    "p": float((1 + (nul_avant <= r0.mean()).sum()) / (1 + N_PERM))}
    par_arome = pd.DataFrame({"arome": m.arome, "rang_avant": r0})
    for nom, f in variantes.items():
        S = {b: M - b * np.abs(f[:, None] - s[None]) for b in BETAS}
        rg = {b: rangs_diag(S[b]) for b in BETAS}
        grille = {str(b): round(float(rg[b].mean()), 2) for b in BETAS}
        # LOAO : beta choisi sur les 19 autres arômes (plus petit beta en cas d'égalité), appliqué à l'arôme tenu à part
        r_loao, b_loao = [], []
        for a in range(n):
            autres = np.arange(n) != a
            b = min(BETAS, key=lambda b: (rg[b][autres].mean(), b))
            b_loao.append(b)
            r_loao.append(rg[b][a])
        r_loao = np.array(r_loao)
        b_tous = min(BETAS, key=lambda b: (rg[b].mean(), b))

        def stat_loao(p):  # même procédure LOAO sur une attribution musique -> arôme mélangée
            fp = f[p]
            rr = {b: 1 + ((M[p] - b * np.abs(fp[:, None] - s[None])) >
                          (M[p, np.arange(n)] - b * np.abs(fp - s))[:, None]).sum(1) for b in BETAS}
            return np.mean([rr[min(BETAS, key=lambda b: (np.delete(rr[b], a).mean(), b))][a] for a in range(n)])
        nul = np.array([stat_loao(p) for p in perms[:2000]])
        out[nom] = {"grille_beta_rang_moyen": grille, "beta_sur_les_20": b_tous,
                    "loao": {"rang_moyen": round(float(r_loao.mean()), 2), "top1": int((r_loao == 1).sum()),
                             "top3": int((r_loao <= 3).sum()), "betas_choisis": sorted(set(b_loao)),
                             "p_2000_perm": float((1 + (nul <= r_loao.mean()).sum()) / (1 + len(nul))),
                             "nul_moyenne": round(float(nul.mean()), 2)},
                    "rho_frais_musique_score_texte": round(float(spearmanr(f, s)[0]), 3)}
        par_arome[f"rang_loao {nom}"] = r_loao
    # règle seule (sans cosinus) : rang par |frais - score| uniquement
    rs = rangs_diag(-np.abs(variantes["global (a priori)"][:, None] - s[None]))
    out["regle_seule (global)"] = {"rang_moyen": round(float(rs.mean()), 2)}
    par_arome["frais_musique"] = variantes["global (a priori)"].round(3)
    par_arome.to_csv(f"{SORTIE}/mesz_arome_NE_PAS_POUSSER.csv", index=False)
    ecrire("mesz_arome", out)


# ------------------------------------------------------------------ cohérence (musiques de la démo)
def coherence(n=2000, k=10):
    """Pour 2 000 musiques de la démo (tirées au hasard) : frais_musique contre score frais moyen des k parfums
    voisins (circulaire après règle : c'est ce qu'on optimise) et contre la fraîcheur Parfumo des voisins
    (familles humaines). Coût : cosinus moyen des voisins, recouvrement avant/après, V/A prédite des voisins."""
    V, r, Zp, sf, F, fam = odeurs()
    M = np.load(f"{BASE}/demo/musiques.npz")
    X = np.load(f"{BASE}/demo/musiques_desc.npy")
    ok = np.where(~np.isnan(X[:, 5]))[0]
    idx = np.random.default_rng(0).choice(ok, n, replace=False)
    Zm, src = M["z"][idx].astype(np.float32), M["source"][idx]  # lu une fois (npz : chaque accès relit le fichier)
    fm = R.frais_musique(X[idx, 5])
    fr = [fam.index(x) for x in R.FRAIS]
    ch = [fam.index(x) for x in R.CHAUD]
    parf_frais = np.nansum(F[:, fr], 1) - np.nansum(F[:, ch], 1)  # fraîcheur Parfumo (familles humaines)
    a_fam = ~np.isnan(F[:, 0])
    va = V["c"][r, 21:23].astype(np.float32)
    res = {}
    for beta in [0, R.BETA]:
        sfv, pfv, cosv, vav, vois = [], [], [], [], []
        for z, f in zip(Zm, fm):
            sim = Zp @ z
            tout = R.reclasser(sim, f, sf, beta)
            o = tout[:k]
            o2 = [j for j in tout if a_fam[j]][:k]
            sfv.append(sf[o].mean()); pfv.append(parf_frais[o2].mean()); cosv.append(sim[o].mean())
            vav.append(va[o].mean(0)); vois.append(set(o))
        res[beta] = (np.array(sfv), np.array(pfv), np.array(cosv), np.array(vav), vois)
    out = {"n_musiques": n, "k": k, "beta": R.BETA, "pente": R.PENTE,
           "sources": pd.Series(src).value_counts().to_dict()}
    for nom, beta in [("avant", 0), ("apres", R.BETA)]:
        sfv, pfv, cosv, vav, _ = res[beta]
        out[nom] = {"rho_frais_musique_vs_score_frais_voisins": round(float(spearmanr(fm, sfv)[0]), 3),
                    "rho_hauteur_vs_fraicheur_parfumo_voisins": round(float(spearmanr(fm, pfv)[0]), 3),
                    "cos_moyen_voisins": round(float(cosv.mean()), 4)}
    a, b = res[0], res[R.BETA]
    out["recouvrement_top10"] = round(float(np.mean([len(x & y) / k for x, y in zip(a[4], b[4])])), 3)
    out["rho_VA_voisins_avant_apres"] = [round(float(spearmanr(a[3][:, j], b[3][:, j])[0]), 3) for j in range(2)]
    ecrire("coherence_demo", out)


# ------------------------------------------------------------------ musiques générées
def z_audio(chemins):
    """z centré (comme requete.py --audio), logits de c et hauteur de chaque fichier. CLAP comme demo.clap_audio
    (jusqu'à 6 extraits de 10 s, moyenne des vecteurs normalisés), mais chargé une seule fois."""
    import torch
    import torch.nn.functional as Fn
    from modele import charger_modele, choisir_gpu
    sys.path.insert(0, f"{ICI}/../features")
    from audio_clap import MODELE, SR as SR_CLAP, decode
    from transformers import ClapFeatureExtractor, ClapModel
    dev = choisir_gpu()
    mod, _ = charger_modele(f"{BASE}/modele_final", "cpu")
    fe = ClapFeatureExtractor.from_pretrained(MODELE)
    cl = ClapModel.from_pretrained(MODELE).to(dev).eval()

    def clap(c):
        vecs = []
        for d in R.debuts(c):
            x = decode(c, float(d))
            if len(x) < SR_CLAP // 2:
                continue
            inp = fe(x, sampling_rate=SR_CLAP, return_tensors="pt")
            e = cl.get_audio_features(input_features=inp["input_features"].to(dev), is_longer=inp["is_longer"].to(dev))
            e = e if torch.is_tensor(e) else e.pooler_output  # transformers v5
            vecs.append(Fn.normalize(e.float(), dim=-1)[0].cpu())
        return Fn.normalize(torch.stack(vecs).mean(0), dim=-1)

    moy = torch.from_numpy(np.load(f"{BASE}/demo/vecteurs_odeurs.npz")["moy_audio"])
    Z, L, H = [], [], []
    for c in chemins:
        with torch.no_grad():
            z = mod.encoder("audio", clap(c)[None])[0]
            L.append(mod.c(z[None])[0].numpy())
            Z.append(Fn.normalize(z - moy, dim=-1).numpy())
        H.append(R.hauteur_fichier(c))
        print(os.path.basename(c), f"hauteur {H[-1]:.1f}", flush=True)
    return np.array(Z), np.array(L), np.array(H)


def bon_cote(Z, H, cote, k=10):
    """Taux de voisins du bon côté (signe du score frais du parfum ; et familles Parfumo frais / chaud)."""
    V, r, Zp, sf, F, fam = odeurs()
    fr, ch = [fam.index(x) for x in R.FRAIS], [fam.index(x) for x in R.CHAUD]
    pf = np.nansum(F[:, fr] > 0, 1) - np.nansum(F[:, ch] > 0, 1)
    a_fam = ~np.isnan(F[:, 0])
    out = {}
    for nom, beta in [("sans_regle", 0), ("avec_regle", R.BETA)]:
        t1, t2, ex = [], [], []
        for z, h, c in zip(Z, H, cote):
            o = R.reclasser(Zp @ z, R.frais_musique(h), sf, beta)
            sg = 1 if c == "frais" else -1
            t1.append(np.mean(np.sign(sf[o[:k]]) == sg))
            o2 = [j for j in o if a_fam[j] and pf[j] != 0][:k]
            t2.append(np.mean(np.sign(pf[o2]) == sg))
            ex.append([V["ids"][r[j]].removeprefix("PARFUM-")[:40] for j in o[:3]])
        out[nom] = {"taux_score_frais": round(float(np.mean(t1)), 3), "taux_familles_parfumo": round(float(np.mean(t2)), 3),
                    "par_fichier": [round(float(x), 2) for x in t1], "exemples_top3": ex}
    return out


def generees():
    """Les musiques générées de la démo (étape 10) : 5 requêtes, avec (generations/) et sans (avant_10/) les mots
    de registre dans le prompt MusicGen. Côté attendu fixé par la requête (agrumes -> frais ; fumée, vanille -> chaud)."""
    cotes = {"agrumes_menthe": "frais", "test_agrumes": "frais", "fumee_cuir": "chaud", "vanilline": "chaud",
             "rose_vanille": "chaud"}
    chemins, cote, gen = [], [], []
    for dossier, g in [("generations", "generation_avec_mots_registre"), ("generations/avant_10", "generation_sans")]:
        for nom, c in cotes.items():
            chemins.append(f"{BASE}/demo/{dossier}/{nom}.wav"); cote.append(c); gen.append(g)
    Z, L, H = z_audio(chemins)
    out = {"fichiers": [f"{g}/{os.path.basename(c)}" for g, c in zip(gen, chemins)], "cote": cote,
           "hauteur": H.round(1).tolist(), "frais_musique": R.frais_musique(H).round(2).tolist(),
           "beta": R.BETA, "pente": R.PENTE, "tous": bon_cote(Z, H, cote)}
    ecrire("generees_demo", out)


# ------------------------------------------------------------------ Diatonic
def diatonic():
    """Exp. 2 de Diatonic Scent Imagery : 7 modes d'une même mélodie, votes Floral/Fresh/Oriental/Woody.
    c (branche interprétable) contre vote des 10 (et 50) parfums voisins, centré sur la moyenne des parfums."""
    Rj = json.load(open(f"{BASE}/modele_final/resultats.json"))["c_diatonic"]
    modes, votes = Rj["modes"], np.array(Rj["votes"])
    dossier = f"{RACINE}/data/odeur_musique/diatonic_scent_imagery/Melodies/Exp 2 Melodies"
    Z, L, H = z_audio([f"{dossier}/{m} Melody Exp2.mp3" for m in modes])
    V, r, Zp, sf, F, fam = odeurs()
    VERS_4 = {"Floral": "Floral", "Powdery": "Floral", "Fruity": "Floral", "Fresh": "Fresh", "Citrus": "Fresh",
              "Green": "Fresh", "Aquatic": "Fresh", "Fougère": "Fresh", "Oriental": "Oriental", "Spicy": "Oriental",
              "Sweet": "Oriental", "Gourmand": "Oriental", "Resinous": "Oriental", "Creamy": "Oriental",
              "Animal": "Oriental", "Woody": "Woody", "Earthy": "Woody", "Chypre": "Woody", "Leathery": "Woody",
              "Smoky": "Woody"}
    F4 = ["Floral", "Fresh", "Oriental", "Woody"]
    M4 = np.zeros((21, 4))
    for i, f in enumerate(fam):
        if f in VERS_4:
            M4[i, F4.index(VERS_4[f])] = 1
    sig = 1 / (1 + np.exp(-L[:, :21]))
    preds = {"c": sig @ M4}
    for k in [10, 50]:
        for nom, beta in [("", 0), (" + règle", R.BETA)]:
            preds[f"vote {k} voisins{nom}"] = np.array([R.familles_vote(R.reclasser(Zp @ z, R.frais_musique(h), sf, beta,
                                                                                    n=max(R.N_RECLASSE, 5 * k)), F, k) @ M4
                                                        for z, h in zip(Z, H)])
    vc = votes - votes.mean(0)
    out = {"modes": modes, "hauteur": H.round(1).tolist()}
    import itertools
    perms = list(itertools.permutations(range(len(modes))))  # 5 040 : p exact (on mélange les modes)
    for nom, P in preds.items():
        pc = P - P.mean(0)
        r = pearsonr(pc.ravel(), vc.ravel())[0]
        nul = np.array([pearsonr(pc[list(q)].ravel(), vc.ravel())[0] for q in perms])
        out[nom] = {"top1_centre": int((pc.argmax(1) == vc.argmax(1)).sum()),
                    "r_centre": round(float(r), 3), "p_exact": round(float((nul >= r - 1e-12).mean()), 3),
                    "ecart_type_entre_modes": round(float(P.std(0).mean()), 4)}
    ecrire("diatonic", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("quoi", choices=["calibrer", "mesz_arome", "coherence", "generees", "diatonic"])
    {"calibrer": calibrer, "mesz_arome": mesz_arome, "coherence": coherence, "generees": generees,
     "diatonic": diatonic}[ap.parse_args().quoi]()
