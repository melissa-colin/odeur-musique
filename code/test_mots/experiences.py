"""Test sans entraînement « le texte fait le pont » : exemples qualitatifs, test A (valence/arousal), test B (Diatonic).

Sorties dans resultats/test_mots/ : exemples.md, va_tableau.md, va_points.csv, diatonic.md, diatonic.json,
resume.json (les figures sont tracées à partir de va_points.csv et diatonic.json par figures.py).
Usage : nice -n 19 python experiences.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

import voisins as V

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prep"))
from common import STOPWORDS, lexicon_va  # noqa: E402

OUT = V.SORTIE
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)
N_TIRAGES = 1000
K = 5
SOURCES_VA = ["MERGE", "DEAM", "PMEMO", "SOUNDTRACKS", "MERP"]

EXEMPLES = [
    ("MERGE-A025", "rap (east coast, hardcore)"),
    ("MUSICCAPS--0Gj8-vB1q4", "ballade piano/cordes, voix douce (MusicCaps)"),
    ("MUSICCAPS-0nk7utNkHOY", "classique lent, violoncelle (MusicCaps)"),
    ("MUSICCAPS-0AGHo8V8HpM", "classique baroque vif, clavecin (MusicCaps)"),
    ("MUSICCAPS-10dur7jhFQM", "électro techno/trance (MusicCaps)"),
    ("MERGE-A014", "électro-pop dansante (MERGE)"),
    ("MERGE-MT0000348553", "folk joyeux (MERGE)"),
    ("MERGE-A028", "métal industriel agressif (MERGE)"),
    ("SOUNDTRACKS-set1_031", "musique de film triste (Soundtracks)"),
    ("MUSICCAPS-03z0rpIkm5g", "reggae/dub (MusicCaps)"),
    ("MUSICCAPS-01PzcPKT3_E", "jazz saxophone (MusicCaps)"),
    ("MERGE-MT0000213542", "new age calme (MERGE)"),
]

# ---------------------------------------------------------------------------
# Correspondance familles -> 4 familles de Diatonic exp. 2 (roue de Michael Edwards)
# ---------------------------------------------------------------------------
PARFUMO_VERS_4 = {
    "Floral": "Floral", "Powdery": "Floral", "Fruity": "Floral",
    "Fresh": "Fresh", "Citrus": "Fresh", "Green": "Fresh", "Aquatic": "Fresh", "Fougère": "Fresh",
    "Oriental": "Oriental", "Spicy": "Oriental", "Sweet": "Oriental", "Gourmand": "Oriental",
    "Resinous": "Oriental", "Creamy": "Oriental", "Animal": "Oriental",
    "Woody": "Woody", "Earthy": "Woody", "Chypre": "Woody", "Leathery": "Woody", "Smoky": "Woody",
    # "Synthetic" : aucune famille de la roue -> ignoré
}
DOEVENT_VERS_4 = {
    "FLORAL": "Floral", "AROMATIC FOUGERE": "Fresh", "CITRUS": "Fresh", "AMBERY (ORIENTAL)": "Oriental",
    "WOODY": "Woody", "CHYPRE": "Woody", "LEATHER": "Woody",
}
FAM4 = ["Floral", "Fresh", "Oriental", "Woody"]
# Références « parfum » de l'exp. 1 (sous-familles) -> famille, d'après les réponses famille/sous-famille
# des participants de l'exp. 2 (tableau croisé de Exp2.xlsx) ; * = sous-famille partagée entre deux familles.
REF_VERS_4 = {
    "Aromatic": "Fresh", "Citrus": "Fresh", "Water": "Fresh", "Green": "Fresh",
    "Floral": "Floral", "SoftFloral": "Floral", "Fruity": "Floral", "FloralOrie": "Floral*",
    "SoftOrient": "Oriental", "Oriental": "Oriental", "WoodyOrien": "Woody*",
    "Wood": "Woody", "MossyWoods": "Woody", "DryWoods": "Woody",
}


def vecteur4(r) -> np.ndarray | None:
    """1 voix répartie sur les 4 familles : accords Parfumo traduits, sinon famille doevent, sinon None."""
    v = np.zeros(4)
    fams = [PARFUMO_VERS_4[a] for a in r.accords22 if a in PARFUMO_VERS_4]
    if not fams and r.famille_doevent in DOEVENT_VERS_4:
        fams = [DOEVENT_VERS_4[r.famille_doevent]]
    if not fams:
        return None
    for f in fams:
        v[FAM4.index(f)] += 1 / len(fams)
    return v


def fmt_ic(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {"moyenne": round(float(np.mean(x)), 4), "ic95": [round(float(lo), 4), round(float(hi), 4)]}


def topk_lignes(M: np.ndarray, E: np.ndarray, k: int, bloc: int = 512) -> tuple[np.ndarray, np.ndarray]:
    idx = np.zeros((len(M), k), dtype=np.int64)
    sim = np.zeros((len(M), k), dtype=np.float32)
    for i in range(0, len(M), bloc):
        S = M[i:i + bloc] @ E.T
        t = np.argpartition(-S, k, axis=1)[:, :k]
        s = np.take_along_axis(S, t, 1)
        o = np.argsort(-s, axis=1)
        idx[i:i + bloc] = np.take_along_axis(t, o, 1)
        sim[i:i + bloc] = np.take_along_axis(s, o, 1)
    return idx, sim


# ---------------------------------------------------------------------------
# 1. Exemples qualitatifs
# ---------------------------------------------------------------------------
def exemples(resume, centre=False):
    suffixe = "_centres" if centre else ""
    lignes = [f"# Exemples qualitatifs : 5 parfums les plus proches de 12 musiques"
              f"{' (vecteurs centrés)' if centre else ''}\n",
              "Similarité cosinus entre le vecteur bge du texte de la musique (unifie/texte, sans V/A) et celui de la "
              "`fiche_entree` du parfum. « Familles » = accords Parfumo, sinon famille doevent ; la ligne "
              "« vote » = distribution des familles Parfumo des 5 voisins (chaque parfum répartit 1 voix sur ses "
              "accords, pondérée par la similarité ; repli doevent pour les parfums sans accords Parfumo).\n"]
    synth = ["| musique | genre | voisin n°1 (cos) | familles dominantes (vote, repli doevent) | cos du plus éloigné |",
             "|---|---|---|---|---|"]
    res_all = []
    for id_, genre in EXEMPLES:
        try:
            t = V.texte_musique(id_)
        except FileNotFoundError:
            lignes.append(f"\n## {id_} — {genre}\n\n(texte absent, exemple ignoré)\n")
            continue
        r = V.chercher(t, K, centre=centre)
        res_all.append({"id": id_, "genre": genre, **r})
        lignes.append(f"\n## {id_} — {genre}\n\nTexte : « {V.extrait(t, 400)} »\n")
        lignes.append("| # | parfum | cos | familles | extrait de la fiche |\n|---|---|---|---|---|")
        for v in r["voisins"]:
            fam = ", ".join(v["parfumo"]) if v["parfumo"] else (f"doevent : {v['doevent']}" if v["doevent"] else "—")
            fiche = v["fiche"].replace("|", "/")
            lignes.append(f"| {v['rang']} | {v['nom']} | {v['similarite']:.3f} | {fam} | {fiche} |")
        d = r["distribution_parfumo_repli_doevent"]
        dist = ", ".join(f"{a} {100 * x:.0f} %" for a, x in list(d.items())[:5]) or "—"
        le = r["plus_eloigne"]
        lignes.append(f"\nVote des 5 voisins : {dist}  \nLe plus éloigné : {le['nom']} (cos {le['similarite']:.3f})\n")
        top3 = ", ".join(f"{a} {100 * x:.0f}%" for a, x in list(d.items())[:3]) or "—"
        v1 = r["voisins"][0]
        synth.append(f"| {id_} | {genre} | {v1['nom']} ({v1['similarite']:.2f}) | {top3} | {le['similarite']:.2f} |")
    (OUT / f"exemples{suffixe}.md").write_text("\n".join(lignes[:2] + ["\n## Synthèse\n"] + synth + lignes[2:]) + "\n")
    (OUT / f"exemples{suffixe}.json").write_text(json.dumps(res_all, ensure_ascii=False, indent=1))
    resume[f"exemples{suffixe}"] = {"n": len(res_all), "fichier": str(OUT / f"exemples{suffixe}.md")}


# ---------------------------------------------------------------------------
# 2. Test A : valence / arousal
# ---------------------------------------------------------------------------
def test_va(resume):
    P, E = V.parfums()
    idx = pd.read_csv(V.UNIFIE / "index.csv", keep_default_na=False,
                      usecols=["id", "cote", "texte", "valence_arousal", "origine_va"])
    m = idx[(idx.cote == "musique") & (idx.origine_va == "humaine")].copy()
    m["source"] = m.id.str.split("-").str[0]
    n_par_source = m.source.value_counts().to_dict()
    m = m[m.texte.astype(str) == "True"].copy()
    va = [json.loads((V.UNIFIE / "valence_arousal" / f"{i}.json").read_text()) for i in m.id]
    assert all(x["origine"] == "humaine" for x in va)
    m["v_h"] = [x["valence"] for x in va]
    m["a_h"] = [x["arousal"] for x in va]
    m["texte_complet"] = [V.texte_musique(i) for i in m.id]
    m["texte_sensory"] = m.texte_complet.apply(V.partie_sensory)
    m = m[m.texte_complet.str.len() > 0].reset_index(drop=True)
    lex = [lexicon_va(t) for t in m.texte_complet]
    m["v_lex_musique"] = [x[0] if x[2] else np.nan for x in lex]
    m["a_lex_musique"] = [x[1] if x[2] else np.nan for x in lex]
    print(f"[VA] {len(m)} musiques avec V/A humaine et texte ; par source {m.source.value_counts().to_dict()}", flush=True)

    vp, ap_ = P.valence.to_numpy(float), P.arousal.to_numpy(float)
    ok_va = ~np.isnan(vp) & ~np.isnan(ap_)
    pool_alea = np.flatnonzero(ok_va)

    res = {"k": K, "n_tirages_hasard": N_TIRAGES, "n_parfums_candidats": len(P),
           "n_parfums_sans_va": int((~ok_va).sum()),
           "n_musiques_va_humaine_par_source_avant_filtre_texte": n_par_source, "variantes": {}}
    points = []
    table = []
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True)
    for variante, col in (("texte complet", "texte_complet"), ("sensory seul", "texte_sensory"),
                          ("texte complet, vecteurs centrés", "texte_complet"),
                          ("sensory seul, vecteurs centrés", "texte_sensory")):
        sub = m[m[col].str.len() > 0].reset_index(drop=True)
        t0 = time.time()
        M = V.encoder(sub[col].tolist(), nom_cache=f"musique_va_{col}")
        print(f"[VA] {variante} : {len(sub)} textes encodés en {time.time() - t0:.0f} s", flush=True)
        EE = E
        if "centrés" in variante:  # on retire la direction moyenne de chaque côté (réduit les « hubs »)
            if col == "texte_complet":  # moyennes gardées pour voisins.py --centre
                np.save(V.CACHE / "moyenne_musique.npy", M.mean(0))
                np.save(V.CACHE / "moyenne_parfums.npy", E.mean(0))
            M = M - M.mean(0)
            M /= np.linalg.norm(M, axis=1, keepdims=True)
            EE = Ec
        nn, sims = topk_lignes(M, EE, K)
        cnt = Counter(nn.ravel().tolist())
        hubs = [{"parfum": P.iloc[j]["name"], "n_musiques": c, "fiche": V.extrait(P.iloc[j].fiche_entree, 100)}
                for j, c in cnt.most_common(5)]
        sub["v_vois"] = np.nanmean(vp[nn], axis=1)
        sub["a_vois"] = np.nanmean(ap_[nn], axis=1)
        sub["cos_moyen"] = sims.mean(1)
        # hasard : 5 parfums tirés au hasard (avec V/A) pour chaque musique, N_TIRAGES fois
        groupes = {"total": np.ones(len(sub), bool)} | {s: (sub.source == s).to_numpy() for s in SOURCES_VA}
        rho_h = {(g, d): [] for g in groupes for d in "va"}
        for _ in range(N_TIRAGES):
            r = pool_alea[RNG.integers(0, len(pool_alea), size=(len(sub), K))]
            alea = {"v": vp[r].mean(1), "a": ap_[r].mean(1)}
            for g, msk in groupes.items():
                if msk.sum() < 3:
                    continue
                for d in "va":
                    rho_h[(g, d)].append(spearmanr(sub[f"{d}_h"].to_numpy()[msk], alea[d][msk]).statistic)
        rv = {}
        for g, msk in groupes.items():
            n = int(msk.sum())
            if n < 3:
                rv[g] = {"n": n, "remarque": "pas de musique avec V/A humaine ET texte d'entrée"}
                table.append(f"| {variante} | {g} | {n} | — | — | — | — | — | — |")
                continue
            s = sub[msk]
            ent = {"n": n}
            cells = []
            for d, nomd in (("v", "valence"), ("a", "arousal")):
                if s[f"{d}_vois"].nunique() < 2:  # ex. Soundtracks « sensory: film soundtrack » partout
                    ent[nomd] = {"remarque": "non calculable : tous les textes (donc tous les voisins) sont identiques"}
                    cells += ["n/c (textes identiques)", "—", "—"]
                    continue
                rho, p = spearmanr(s[f"{d}_h"], s[f"{d}_vois"])
                h = fmt_ic(rho_h[(g, d)])
                ok = s[f"{d}_lex_musique"].notna()
                rho_lex = spearmanr(s[f"{d}_h"][ok], s[f"{d}_lex_musique"][ok]).statistic if ok.sum() > 2 else np.nan
                ent[nomd] = {"spearman_voisins": round(float(rho), 4), "p": float(p), "hasard": h,
                             "repere_lexique_du_texte_musique": round(float(rho_lex), 4)}
                hors = "**" if (rho > h["ic95"][1] or rho < h["ic95"][0]) else ""
                cells += [f"{hors}{rho:+.3f}{hors}", f"{h['moyenne']:+.3f} [{h['ic95'][0]:+.3f} ; {h['ic95'][1]:+.3f}]",
                          f"{rho_lex:+.3f}" if variante == "texte complet" else "(idem)" if "complet" in variante else "—"]
            rv[g] = ent
            table.append(f"| {variante} | {g} | {n} | " + " | ".join(cells) + " |")
        res["variantes"][variante] = rv
        res["variantes"][variante]["cos_moyen_voisins"] = round(float(sub.cos_moyen.mean()), 4)
        res["variantes"][variante]["hubs"] = {
            "n_parfums_distincts_parmi_les_voisins": len(cnt), "n_places_de_voisin": int(nn.size),
            "part_des_places_prises_par_les_10_plus_frequents": round(sum(c for _, c in cnt.most_common(10)) / nn.size, 4),
            "top5": hubs}
        for _, r in sub.iterrows():
            points.append({"variante": variante, "id": r.id, "source": r.source, "v_h": r.v_h, "a_h": r.a_h,
                           "v_vois": r.v_vois, "a_vois": r.a_vois})
        # k = 20 (robustesse, total seulement)
        nn20, _ = topk_lignes(M, EE, 20)
        res["variantes"][variante]["k20_total"] = {
            "valence": round(float(spearmanr(sub.v_h, np.nanmean(vp[nn20], 1)).statistic), 4),
            "arousal": round(float(spearmanr(sub.a_h, np.nanmean(ap_[nn20], 1)).statistic), 4)}
    res["n_musiques_sans_partie_sensory"] = int((m.texte_sensory.str.len() == 0).sum())
    res["n_musiques_sans_partie_sensory_par_source"] = m[m.texte_sensory.str.len() == 0].source.value_counts().to_dict()
    res["valence_parfums"] = {"origine": "lexique NRC-VAD v2.1 (odeurs.parquet, va_source=lexique)",
                              "moyenne": round(float(np.nanmean(vp)), 4), "ecart_type": round(float(np.nanstd(vp)), 4)}
    res["arousal_parfums"] = {"moyenne": round(float(np.nanmean(ap_)), 4), "ecart_type": round(float(np.nanstd(ap_)), 4)}
    pd.DataFrame(points).to_csv(OUT / "va_points.csv", index=False)
    entete = ["| variante | source | n | ρ V (voisins) | ρ V hasard : moy. [IC 95 %] | ρ V repère lexique musique "
              "| ρ A (voisins) | ρ A hasard : moy. [IC 95 %] | ρ A repère lexique musique |",
              "|---|---|---|---|---|---|---|---|---|"]
    (OUT / "va_tableau.md").write_text("\n".join(entete + table) + "\n")
    resume["test_A_valence_arousal"] = res


# ---------------------------------------------------------------------------
# 3. Test B : Diatonic
# ---------------------------------------------------------------------------
BRUIT = {"kind", "her", "slightly", "nothing", "think", "makes", "make", "something", "really", "quite", "bit",
         "feel", "feeling", "felt", "reminds", "like", "thing", "things", "time", "times", "made", "being", "way"}


def texte_mots(target_words: str, n=30) -> str:
    c = json.loads(target_words)
    mots = [w for w, _ in sorted(c.items(), key=lambda x: -x[1]) if w not in STOPWORDS and w not in BRUIT and len(w) > 2]
    return ", ".join(mots[:n])


def texte_themes(target_themes: str) -> str:
    c = json.loads(target_themes)
    return ", ".join(w.replace("_", " ").lower() for w, n in sorted(c.items(), key=lambda x: -x[1]) if n >= 2)


def test_diatonic(resume):
    P, E = V.parfums()
    vec4 = [vecteur4(r) for _, r in P.iterrows()]
    pool = np.array([v is not None for v in vec4])
    F = np.stack([v if v is not None else np.zeros(4) for v in vec4])
    Ep, Fp = E[pool], F[pool]
    a_parfumo = np.array([len(a) > 0 and any(x in PARFUMO_VERS_4 for x in a) for a in P.accords22])[pool]
    prior = Fp.mean(0)
    print(f"[Diatonic] {pool.sum()} parfums avec une famille (dont {a_parfumo.sum()} via Parfumo) ; "
          f"a priori {dict(zip(FAM4, prior.round(3)))}", flush=True)

    ev = pd.read_parquet(V.DERIVED / "eval.parquet")
    d = ev[ev.dataset == "diatonic_scent_imagery"]
    e1 = d[d.subset == "exp1"].set_index("stimulus")
    e2 = d[d.subset == "exp2"].set_index("stimulus")
    refs = d[d.subset == "exp1_fragrance_ref"].set_index("stimulus")
    modes = ["Ionian", "Dorian", "Phrygian", "Lydian", "Mixolydian", "Aeolian", "Locrian"]
    votes = {mo: np.array([json.loads(e2.loc[mo, "target_family_votes"]).get(f, 0) for f in FAM4], float) for mo in modes}
    votes = {mo: v / v.sum() for mo, v in votes.items()}

    Epc = Ep - E.mean(0)
    Epc /= np.linalg.norm(Epc, axis=1, keepdims=True)

    def dist(M, k, centre=False):
        if centre:
            M = np.stack([V.centrer_musique(x) for x in M])
        nn, sims = topk_lignes(M, Epc if centre else Ep, k)
        sims = np.clip(sims, 1e-6, None)
        D = np.stack([(Fp[r] * s[:, None]).sum(0) for r, s in zip(nn, sims)])
        return D / D.sum(1, keepdims=True), nn, sims

    out = {"familles": FAM4, "table_parfumo_vers_4": PARFUMO_VERS_4, "table_doevent_vers_4": DOEVENT_VERS_4,
           "n_parfums_avec_famille": int(pool.sum()), "a_priori_tous_parfums": dict(zip(FAM4, prior.round(4).tolist())),
           "votes_exp2": {mo: dict(zip(FAM4, v.round(4).tolist())) for mo, v in votes.items()}, "variantes": {}}
    md = []
    for nom_t, fn, col in (("mots exp.1 (30 plus fréquents)", texte_mots, "target_words"),
                           ("thèmes exp.1 (≥ 2 occurrences)", texte_themes, "target_themes")):
        textes = [fn(e1.loc[mo, col]) for mo in modes]
        M = V.encoder(textes)
        for k, centre in ((5, False), (50, False), (5, True)):
            D, nn, sims = dist(M, k, centre)
            r_mode, top1 = [], []
            lignes_modes = []
            for i, mo in enumerate(modes):
                r = pearsonr(D[i], votes[mo]).statistic
                hit = FAM4[int(np.argmax(D[i]))] == FAM4[int(np.argmax(votes[mo]))]
                r_mode.append(r)
                top1.append(hit)
                lignes_modes.append({"mode": mo, "texte": textes[i], "prediction": dict(zip(FAM4, D[i].round(4).tolist())),
                                     "votes": dict(zip(FAM4, votes[mo].round(4).tolist())), "pearson": round(float(r), 4),
                                     "top1_predit": FAM4[int(np.argmax(D[i]))], "top1_vote": FAM4[int(np.argmax(votes[mo]))],
                                     "top1_ok": bool(hit),
                                     "voisins": [P[pool].iloc[j]["name"] for j in nn[i][:5]]})
            # même famille, à travers les 7 modes : la prédiction suit-elle les variations des votes ?
            par_famille = {f: round(float(spearmanr(D[:, j], [votes[mo][j] for mo in modes]).statistic), 4)
                           for j, f in enumerate(FAM4)}
            # hasard : k parfums (avec famille) tirés au hasard par mode
            hr, ht = [], []
            for _ in range(N_TIRAGES):
                rr, tt = [], 0
                for mo in modes:
                    x = Fp[RNG.integers(0, len(Fp), k)].sum(0)
                    x = x / x.sum()
                    rr.append(pearsonr(x, votes[mo]).statistic if x.std() > 0 else 0.0)
                    tt += FAM4[int(np.argmax(x))] == FAM4[int(np.argmax(votes[mo]))]
                hr.append(np.mean(rr))
                ht.append(tt)
            prior_r = np.mean([pearsonr(prior, votes[mo]).statistic for mo in modes])
            prior_t = sum(FAM4[int(np.argmax(prior))] == FAM4[int(np.argmax(votes[mo]))] for mo in modes)
            cle = f"{nom_t} | k={k}" + (" | centré" if centre else "")
            out["variantes"][cle] = {
                "pearson_moyen_par_mode": round(float(np.mean(r_mode)), 4), "top1": int(sum(top1)),
                "hasard": {"pearson_moyen": fmt_ic(hr), "top1": fmt_ic(ht)},
                "a_priori": {"pearson_moyen": round(float(prior_r), 4), "top1": int(prior_t),
                             "famille": FAM4[int(np.argmax(prior))]},
                "spearman_a_travers_les_modes_par_famille": par_famille, "modes": lignes_modes}
            md.append(f"| {nom_t} | {k}{' (centré)' if centre else ''} | {np.mean(r_mode):+.2f} | {fmt_ic(hr)['moyenne']:+.2f} "
                      f"[{fmt_ic(hr)['ic95'][0]:+.2f} ; {fmt_ic(hr)['ic95'][1]:+.2f}] | {prior_r:+.2f} | "
                      f"{sum(top1)}/7 | {fmt_ic(ht)['moyenne']:.1f} [{fmt_ic(ht)['ic95'][0]:.0f} ; {fmt_ic(ht)['ic95'][1]:.0f}] | "
                      f"{prior_t}/7 ({FAM4[int(np.argmax(prior))]}) | "
                      + ", ".join(f"{f} {v:+.2f}" for f, v in par_famille.items()) + " |")
    # contrôle côté odeurs : les mots des participants sur les 14 sous-familles de référence
    ctrl = []
    noms = list(refs.index)
    textes = [texte_mots(refs.loc[s, "target_words"]) for s in noms]
    Mref = V.encoder(textes)
    for centre in (False, True):
        D, nn, _ = dist(Mref, 5, centre)
        ctrl_c = []
        for i, s in enumerate(noms):
            vrai = REF_VERS_4.get(s, "?")
            pred = FAM4[int(np.argmax(D[i]))]
            ctrl_c.append(pred == vrai.rstrip("*"))
        out[f"controle_top1_14{'_centre' if centre else ''}"] = int(sum(ctrl_c))
    D, nn, _ = dist(Mref, 5)
    for i, s in enumerate(noms):
        vrai = REF_VERS_4.get(s, "?")
        pred = FAM4[int(np.argmax(D[i]))]
        ctrl.append({"reference": s, "famille": vrai, "prediction": pred, "ok": pred == vrai.rstrip("*"),
                     "distribution": dict(zip(FAM4, D[i].round(3).tolist())), "texte": textes[i],
                     "voisins": [P[pool].iloc[j]["name"] for j in nn[i]]})
    nets = [c for c in ctrl if not c["famille"].endswith("*")]
    out["controle_references_parfum_exp1"] = {
        "k": 5, "top1_14": int(sum(c["ok"] for c in ctrl)), "top1_12_non_ambigues": int(sum(c["ok"] for c in nets)),
        "hasard_top1_attendu_si_uniforme": "1/4 par référence", "details": ctrl}
    (OUT / "diatonic.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    ent = ["| texte du mode | k | r de Pearson moyen (par mode, 4 familles) | hasard : moy. [IC 95 %] | a priori (toutes les familles) "
           "| top-1 | top-1 hasard : moy. [IC 95 %] | top-1 a priori | Spearman à travers les 7 modes, par famille |",
           "|---|---|---|---|---|---|---|---|---|"]
    (OUT / "diatonic.md").write_text("\n".join(ent + md) + "\n")
    resume["test_B_diatonic"] = {k: v for k, v in out.items() if k not in ("variantes", "controle_references_parfum_exp1")} | {
        "variantes": {c: {kk: vv for kk, vv in v.items() if kk != "modes"} for c, v in out["variantes"].items()}}
    resume["test_B_diatonic"]["controle_references_parfum_exp1"] = {
        k: v for k, v in out["controle_references_parfum_exp1"].items() if k != "details"}


def main():
    quoi = sys.argv[1:] or ["exemples", "va", "diatonic"]
    f = OUT / "resume.json"
    resume = json.loads(f.read_text()) if f.exists() else {}
    resume.update({"modele": V.MODELE, "date": time.strftime("%Y-%m-%d %H:%M"), "materiel": "CPU (16 threads)"})
    if "va" in quoi:  # en premier : calcule aussi les moyennes utilisées par --centre
        test_va(resume)
    if "exemples" in quoi:
        exemples(resume)
        exemples(resume, centre=True)
    if "diatonic" in quoi:
        test_diatonic(resume)
    f.write_text(json.dumps(resume, ensure_ascii=False, indent=1, default=float))
    print("écrit", f)


if __name__ == "__main__":
    main()
