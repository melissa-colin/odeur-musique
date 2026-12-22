"""Étape 11, partie qui demande les données de deepeirb (CLAP des improvisations Mesz et des pubs, split de test
avec V/A humaine, 372 extraits de l'étape 10). PAS ENCORE LANCÉ (SSH coupé le 21/12) : voir 11_musique_vers_odeur.md.

Sur deepeirb, depuis code/musique_odeur/ (env odeur ; HF_HOME=/data1/mcolin006/odeur-musique/hf_cache) :
  python deepeirb.py mesz        -> rangs par improvisation avant/après + familles par vote contre le panel (n = 20)
  python deepeirb.py pubs        -> chanson -> parfum parmi les 84, avant/après
  python deepeirb.py coherence   -> ρ V/A humaine de la musique <-> V/A des 10 parfums voisins, avant/après
  python deepeirb.py generees    -> taux du bon côté pour les 372 extraits de l'étape 10
PENTE et BETA sont ceux de code/modele/regle_musique.py (calés hors de ces tests, voir evaluer.py).
"""
import os
import sys
import json
import argparse
import importlib.util
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ICI}/../modele")
import donnees
import regle_musique as R
from modele import charger_modele, choisir_gpu

B = donnees.RACINE
SORTIE = f"{B}/resultats/musique_vers_odeur"
os.makedirs(SORTIE, exist_ok=True)
MODELE = f"{B}/resultats/modele_final"


def module(chemin, nom):  # code/mesz/tester.py et code/pubs/tester.py ont le même nom de module
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ecrire(nom, d):
    json.dump(d, open(f"{SORTIE}/{nom}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(d, indent=1, ensure_ascii=False))


def ref_frais():
    """Moyenne et écart-type du score frais brut sur les parfums de la démo (même référence que evaluer.py)."""
    V = np.load(f"{B}/resultats/demo/vecteurs_odeurs.npz")
    fam = list(V["familles"])
    L = R.logits_c(V["c"][V["types"] == "parfum", :21])
    s = L[:, [fam.index(n) for n in R.FRAIS]].sum(1) - L[:, [fam.index(n) for n in R.CHAUD]].sum(1)
    return s.mean(), s.std(), fam


def frais_logits(L, fam, ref):
    s = L[:, [fam.index(n) for n in R.FRAIS]].sum(1) - L[:, [fam.index(n) for n in R.CHAUD]].sum(1)
    return (s - ref[0]) / ref[1]


def parfums_demo():
    V = np.load(f"{B}/resultats/demo/vecteurs_odeurs.npz")
    fam = list(V["familles"])
    r = np.where(V["types"] == "parfum")[0]
    return V["z"][r].astype(np.float32), R.familles_parfumo(V["noms"][r], fam), fam


# ------------------------------------------------------------------ Mesz (280 improvisations)
def mesz():
    T = module(f"{ICI}/../mesz/tester.py", "tester_mesz")
    dev = choisir_gpu()
    P = T.panel()
    ta, _, _ = T.textes(P)
    ids, A, lab, pian = T.charger_audio()
    Z, fam = T.z_tout(MODELE, {"a": T.bge(ta, dev)}, A, dev)
    za, ca = Z["audio"]
    S = za @ Z["a"][0].T
    s = pd.read_csv(f"{B}/resultats/generation_hauteur/mesz_par_arome_NE_PAS_POUSSER.csv").score_regle.values
    h = pd.read_csv(f"{B}/data/mesz/desc.csv").set_index("id").loc[ids, "hauteur_midi"].values
    out = {"n": len(ids), "beta": R.BETA, "pente": R.PENTE, "avant": T.mesures(S, lab, pian),
           "attention": "BETA a été choisi sur ces mêmes 20 arômes (niveau arôme) : pas indépendant"}
    for nom, f in [("apres (hauteur globale)", R.frais_musique(h)),
                   ("apres (hauteur standardisée sur les 280)", R.PENTE * (h - h.mean()) / h.std())]:
        out[nom] = T.mesures(S - R.BETA * np.abs(f[:, None] - s[None]), lab, pian)
    # familles par vote des 10 parfums voisins (z centrés de la démo) contre c, moyennes par arôme vs panel
    Zp, F, fam_d = parfums_demo()
    vote = np.array([R.familles_vote(np.argsort(-(Zp @ z)), F) for z in za])
    moy = lambda x: np.array([x[lab == a].mean(0) for a in range(len(T.NUM))])
    vm, cm = moy(vote), moy(ca[:, :21])
    lignes, par_arome = [], {"arome": [T.AROMES[n][1] for n in T.NUM]}
    for f, col, sg in T.FAM_PANEL:
        i = fam.index(f)
        for nom, X in [("c", cm), ("vote10", vm)]:
            r, p = spearmanr(sg * X[:, i], P[col].values)
            lignes.append({"famille": f, "panel": col, "prediction": nom, "rho_signe": round(float(r), 3),
                           "p": round(float(p), 4)})
            par_arome[f"{f}_{nom}"] = X[:, i].round(4)
    out["familles"] = lignes
    out["familles_rho_moyen"] = {n: round(float(np.mean([l["rho_signe"] for l in lignes if l["prediction"] == n])), 3)
                                 for n in ["c", "vote10"]}
    pd.DataFrame(par_arome).to_csv(f"{SORTIE}/mesz_familles_NE_PAS_POUSSER.csv", index=False)
    ecrire("mesz_impro", out)


# ------------------------------------------------------------------ pubs
def pubs():
    T = module(f"{ICI}/../pubs/tester.py", "tester_pubs")
    dev = choisir_gpu()
    p, parfums, chansons, Tx, A, _ = T.charger_paires()
    zp, za, va_p, va_a = T.z_centres(MODELE, Tx, A, dev)
    mod, cfg = charger_modele(MODELE, dev)
    with torch.no_grad():
        L = mod.c(mod.encoder("texte", torch.as_tensor(Tx, device=dev))).cpu().numpy()[:, :21]
    s = frais_logits(L, cfg["familles"], ref_frais())
    h = pd.read_csv(f"{B}/data/pubs_parfums/desc.csv").set_index("id").loc[chansons, "hauteur_midi"].values
    f = R.frais_musique(h)
    S = zp @ za.T  # parfums x chansons
    out = {"n_paires": len(p), "n_parfums": len(parfums), "n_chansons": len(chansons), "beta": R.BETA,
           "avant": T.tout_mesurer(S, p), "apres": T.tout_mesurer(S - R.BETA * np.abs(s[:, None] - f[None]), p),
           "regle_seule": T.tout_mesurer(-np.abs(s[:, None] - f[None]), p),
           "rho_frais_chanson_parfum_des_paires": round(float(spearmanr(f[p.ic], s[p.ip])[0]), 3)}
    ecrire("pubs", out)


# ------------------------------------------------------------------ cohérence V/A (test, V/A humaine)
def coherence(k=10):
    """Comme evaluer.py (g) : musiques de test à V/A humaine -> 10 parfums voisins (z centrés), ρ V et ρ A ;
    avant / après la règle, sur les musiques de test dont la hauteur est dans resultats/demo/musiques_desc.npy."""
    dev = choisir_gpu()
    mod, cfg = charger_modele(MODELE, dev)
    D, X = donnees.charger()
    Zf = lambda m, x: torch.cat([mod.encoder(m, torch.as_tensor(np.array(x[i:i + 8192]), device=dev).float())
                                 for i in range(0, len(x), 8192)])
    Md = np.load(f"{B}/resultats/demo/musiques.npz")
    Hd = dict(zip(Md["id"], np.load(f"{B}/resultats/demo/musiques_desc.npy")[:, 5]))
    kh = donnees.indices(D, "mus", "test", humaine=True)
    kh = np.array([i for i in kh if not np.isnan(Hd.get(D["mus_id"][i], np.nan))])
    h = np.array([Hd[D["mus_id"][i]] for i in kh])
    with torch.no_grad():
        zq = Zf("audio", X["audio"][D["mus_ia"][kh]])
        zpar = Zf("texte", X["texte"][D["parf_it"]])
        s = frais_logits(mod.c(zpar).cpu().numpy()[:, :21], cfg["familles"], ref_frais())
    vac = D["parf_va"]
    ok = ~np.isnan(vac).any(1)
    zc2, s, vac = (zpar[ok] - zpar[ok].mean(0)), s[ok], vac[ok]
    sim = ((zq - zq.mean(0)) @ zc2.T).cpu().numpy()
    f = R.frais_musique(h)
    out = {"n_musiques": len(kh), "k": k, "beta": R.BETA}
    for nom, beta in [("avant", 0), ("apres", R.BETA)]:
        v = np.array([R.reclasser(sim[i], f[i], s, beta)[:k] for i in range(len(kh))])
        moyv = vac[v].mean(1)
        out[nom] = {d: round(float(spearmanr(moyv[D["mus_vah"][kh][:, j], j],
                                             D["mus_va"][kh][D["mus_vah"][kh][:, j], j])[0]), 3) for j, d in enumerate("VA")}
        out[nom]["rho_frais"] = round(float(spearmanr(f, s[v].mean(1))[0]), 3)
    ecrire("coherence_test", out)


# ------------------------------------------------------------------ 372 extraits de l'étape 10
def generees():
    E = module(f"{ICI}/evaluer.py", "evaluer_mo")
    g = f"{B}/resultats/generation_hauteur"
    d = pd.read_csv(f"{g}/descripteurs.csv")
    q = {x["id"]: x for x in json.load(open(f"{g}/requetes.json"))}
    cote = []
    for r in d.requete:
        x = q[r]
        if x["groupe"] == "mesz":
            cote.append("frais" if x["score"] > 0.5 else "chaud" if x["score"] < -0.5 else "")
        else:
            cote.append(x["attendu"] if x["attendu"] in ("frais", "chaud") else "")
    d["cote"] = cote
    d = d[d.cote != ""].reset_index(drop=True)
    Z, L, H = E.z_audio([f"{g}/wav/{x}.wav" for x in d.fichier])
    out = {"n": len(d), "beta": R.BETA, "pente": R.PENTE,
           "attention": "PENTE calée sur les extraits « forte » hors Mesz : le sous-ensemble hors_mesz n'est pas indépendant"}
    for nom, m in [("mesz", d.requete.str.startswith("mesz")), ("hors_mesz", d.requete.str.startswith("hors"))]:
        for var in ["sans", "forte", "tous"]:
            mm = m & ((d.variante == var) if var != "tous" else True)
            r = E.bon_cote(Z[mm.values], H[mm.values], d.cote[mm].tolist())
            out[f"{nom}_{var}"] = {k: {a: b for a, b in v.items() if a.startswith("taux")} for k, v in r.items()}
            out[f"{nom}_{var}"]["n"] = int(mm.sum())
    ecrire("generees_372", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("quoi", choices=["mesz", "pubs", "coherence", "generees"])
    {"mesz": mesz, "pubs": pubs, "coherence": coherence, "generees": generees}[ap.parse_args().quoi]()
