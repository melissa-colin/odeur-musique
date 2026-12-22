"""Écrit data/derived/resume_quantites.json : quantités finales par TYPE de données (odeur, musique, évaluation,
lexique). Lit odeurs.parquet, music.parquet, eval.parquet (sans les modifier) et data/vocab/."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import DATA, DERIVED, GEMS_TERMS, GEOS_TERMS, MOOD_TERMS, EMOTION_VOCAB, NRC_DIR

# Sources musique dont emotion_words vient directement d'une annotation (cf. build_music.py) ; ailleurs les mots
# d'émotion sont extraits des tags / légendes avec le vocabulaire de common.py.
MUSIC_EMO_ANNOT = {"mirex_like": "catégorie AllMusic", "4q": "moods AllMusic", "merge": "MoodsAll AllMusic",
                   "emotify": "GEMS-9 votés", "cal500": "Emotion-* soft ≥ 0,5", "emid": "feeling ≥ 25 % auditeurs",
                   "soundtracks": "échelles discrètes ≥ 5", "pmemo": "commentaires SoundCloud (vocabulaire)"}


def it(n, cote, type_, datasets, unite, detail=""):
    return dict(cote=cote, type=type_, datasets=sorted(set(datasets)), n=int(n) if not isinstance(n, float) else
                round(n, 1), unite=unite, detail=detail)


def per_source(mask, df, col="sources"):
    c = {}
    for s in df.loc[mask, col]:
        for x in (s if isinstance(s, (list, np.ndarray)) else [s]):
            c[x] = c.get(x, 0) + 1
    return c


def fmt(d):
    return ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda x: -x[1]))


def odeurs():
    o = pd.read_parquet(DERIVED / "odeurs.parquet")
    out = []
    pf = o[o.type == "parfum"]
    has_in = pf.fiche_entree.fillna("") != ""
    bys = pf.descriptors_by_source.map(json.loads)
    tbs = pf.text_by_source.map(json.loads)
    c = per_source(has_in, pf)
    c.pop("perfume_dataset", None)  # perfume-dataset n'apporte aucun texte d'entrée (description gabarit = accords)
    out.append(it(has_in.sum(), "odeur", "parfums avec texte (entrée, fiche_entree non vide)", list(c), "parfums",
                  f"{int((has_in & (pf.descriptors.map(len) > 0)).sum())} avec notes, "
                  f"{int((has_in & (pf.text != '')).sum())} avec description libre ; lignes par source "
                  f"(un parfum peut en avoir plusieurs) : {fmt(c)}"))
    for col, nm, ds, ncl in [("accords22", "Parfumo, 21 accords (multi-étiquette)", ["parfumo"], 21),
                             ("famille_doevent", "doevent, famille (7 classes)", ["doevent_perfume"], 7),
                             ("sousfamille_doevent", "doevent, sous-famille (15 classes)", ["doevent_perfume"], 15),
                             ("famille_scento", "Scento, famille principale + secondaire (14 classes)", ["scento"], 14)]:
        m = pf[col].map(lambda x: len(x) > 0 if not isinstance(x, str) else x != "")
        nin = int((m & has_in).sum())
        out.append(it(m.sum(), "odeur", f"parfums avec famille (cible) — {nm}", ds, "parfums",
                      f"{nin} ont aussi un texte d'entrée ; {ncl} classes"))
    anyf = (pf.accords22.map(len) > 0) | (pf.famille_doevent != "") | (pf.famille_scento.map(len) > 0)
    out.append(it(anyf.sum(), "odeur", "parfums avec au moins une famille (une des 3 classifications)",
                  ["parfumo", "doevent_perfume", "scento"], "parfums",
                  f"{int((anyf & has_in).sum())} avec texte d'entrée ; "
                  f"{int(((pf.accords22.map(len) > 0).astype(int) + (pf.famille_doevent != '').astype(int) + (pf.famille_scento.map(len) > 0).astype(int) >= 2).sum())} ont ≥ 2 classifications"))
    ebs = pf.emotion_words_by_source.map(json.loads)
    has_emo = pf.emotion_words.map(len) > 0
    n_rule = int(ebs.map(lambda d: bool(d.get("perfume_dataset"))).sum())
    n_sc = int(ebs.map(lambda d: bool(d.get("scento"))).sum())
    n_extr = int((pf.apply(lambda r: len(set(r.emotion_words) - set(w for ws in json.loads(r.emotion_words_by_source).values() for w in ws)) > 0, axis=1)).sum())
    out.append(it(has_emo.sum(), "odeur", "parfums avec mots d'humeur", ["perfume_dataset", "scento", "doevent_perfume",
                                                                        "kaggle_luckyscent", "perfume_occasion", "parfumo"],
                  "parfums", f"{n_rule} par les règles perfume-dataset (fonction des accords, hors fiche_entree), "
                             f"{n_sc} Scento « character », {n_extr} avec mots extraits du texte/notes par le "
                             f"vocabulaire d'émotions"))
    out.append(it((pf.occasion != "").sum(), "odeur", "parfums avec étiquette d'occasion", ["perfume_occasion"],
                  "parfums", "everyday / going out / formal / casual-relaxed ; textes originaux seulement"))
    mol = o[o.type == "molecule"]
    m1 = mol.descriptors.map(len) > 0
    wsrc = {}
    for d in mol.loc[m1, "descriptors_by_source"].map(json.loads):
        for k in d:
            wsrc[k] = wsrc.get(k, 0) + 1
    out.append(it(m1.sum(), "odeur", "molécules avec mots", list(wsrc), "molécules (CID)",
                  "CID ayant des mots, par source de mots : " + fmt(wsrc)))
    m2 = mol.text != ""
    out.append(it(m2.sum(), "odeur", "molécules avec texte libre", ["arctander_1960"], "molécules (CID)",
                  "descriptions Arctander 1960"))
    m3 = mol.valence_human.notna()
    vs = {}
    for s in mol.loc[m3, "valence_human_source"]:
        for x in s.split("+"):
            vs[x] = vs.get(x, 0) + 1
    out.append(it(m3.sum(), "odeur", "molécules avec valence humaine", list(vs), "molécules (CID)", fmt(vs)))
    no = o[o.type == "odeur_nommee"]
    out.append(it(no.valence_human.notna().sum(), "odeur", "odeurs nommées avec valence humaine",
                  ["moss2016", "dejou2026"], "odeurs (nom)", fmt(no.source.value_counts().to_dict()) +
                  " ; texte = nom de l'odeur ; Moss 1–7 → (x−1)/6, Dejou 1–9 → (x−1)/8"))
    mat = o[o.type == "matiere"]
    out.append(it(len(mat), "odeur", "matières premières (avec texte « smell » et famille de matière)", ["scento"],
                  "matières", f"{int((mat.text != '').sum())} avec texte, "
                              f"{mat.famille_matiere_scento.replace('', np.nan).nunique()} familles de matière"))
    emb = DERIVED / "emb_text_odeurs.npy"
    if emb.exists():
        a = np.load(emb, mmap_mode="r")
        out.append(it(a.shape[0], "odeur", "embeddings texte odeurs (bge-base-en-v1.5, sur fiche_entree)",
                      sorted(o.source.unique()), "lignes", f"{a.shape[0]} × {a.shape[1]}"))
    return out


def musique():
    m = pd.read_parquet(DERIVED / "music.parquet", columns=["id", "source", "audio_present", "duration_s",
                                                            "caption_kind", "tags", "emotion_words", "va_source"])
    out = []
    pres = m.audio_present.astype(bool)
    vc = lambda mask: m.loc[mask, "source"].value_counts().to_dict()
    out.append(it(pres.sum(), "musique", "extraits avec audio présent", list(vc(pres)), "extraits",
                  f"sur {len(m)} lignes ; " + fmt(vc(pres))))
    h = m.loc[pres, "duration_s"].fillna(0).sum() / 3600
    hs = (m[pres].groupby("source").duration_s.sum() / 3600).round(1).to_dict()
    out.append(it(float(h), "musique", "heures d'audio présent", list(hs), "heures",
                  f"{int(m.loc[pres, 'duration_s'].isna().sum())} extraits présents sans durée ; " + fmt(hs)))
    for kind, nm in (("human", "extraits avec légende humaine"), ("generated", "extraits avec légende générée")):
        mk = m.caption_kind == kind
        out.append(it(mk.sum(), "musique", nm, list(vc(mk)), "extraits",
                      f"dont {int((mk & pres).sum())} avec audio présent ; " + fmt(vc(mk))))
    mt = m.tags.map(len) > 0
    out.append(it(mt.sum(), "musique", "extraits avec tags", list(vc(mt)), "extraits",
                  f"dont {int((mt & pres).sum())} avec audio présent"))
    me = (m.emotion_words.map(len) > 0) & m.source.isin(list(MUSIC_EMO_ANNOT))
    out.append(it(me.sum(), "musique", "extraits avec mots d'émotion humains", list(vc(me)), "extraits",
                  f"dont {int((me & pres).sum())} avec audio présent ; " + fmt(vc(me)) + " ; origine : " +
                  "; ".join(f"{k} = {v}" for k, v in MUSIC_EMO_ANNOT.items()) +
                  " (pmemo : extraits de commentaires humains, bruité)"))
    mx = (m.emotion_words.map(len) > 0) & ~m.source.isin(list(MUSIC_EMO_ANNOT))
    out.append(it(mx.sum(), "musique", "extraits avec mots d'émotion extraits des tags/légendes (vocabulaire)",
                  list(vc(mx)), "extraits", fmt(vc(mx)) + " ; mtg_jamendo : à partir de tags mood/theme humains"))
    va = m.va_source == "annot"
    out.append(it(va.sum(), "musique", "extraits avec valence/arousal humaine", list(vc(va)), "extraits",
                  f"dont {int((va & pres).sum())} avec audio présent ; " + fmt(vc(va))))
    return out


def evaluation():
    e = pd.read_parquet(DERIVED / "eval.parquet", columns=["id", "dataset", "subset", "audio_present"])
    out = []
    for ds, g in e.groupby("dataset"):
        sub = g.groupby("subset").size().to_dict()
        out.append(it(len(g), "evaluation", f"extraits d'évaluation — {ds}", [ds], "lignes (extraits/stimulus)",
                      f"{int(g.audio_present.astype(bool).sum())} avec audio présent ; sous-ensembles : {fmt(sub)}"))
    return out


def lexiques():
    V = DATA / "vocab"
    out = []
    nrc = pd.read_csv(NRC_DIR / "NRC-VAD-Lexicon-v2.1.txt", sep="\t", keep_default_na=False, quoting=3)
    out.append(it(len(nrc), "lexique", "NRC VAD v2.1", ["nrc_vad"], "termes",
                  f"dont {int(nrc.term.astype(str).str.contains(' ').sum())} expressions multi-mots ; valence, "
                  f"arousal, dominance"))
    lan = pd.read_csv(V / "lancaster/Data/Lancaster_sensorimotor_norms_for_39707_words.csv", usecols=[0])
    out.append(it(len(lan), "lexique", "Lancaster sensorimotor norms", ["lancaster"], "mots",
                  "11 dimensions sensorimotrices (dont olfactive, gustative, auditive)"))
    b = pd.read_excel(V / "binder/WordSet1_Ratings.xlsx")
    out.append(it(len(b), "lexique", "Binder et al. 2016 (attributs conceptuels)", ["binder"], "mots",
                  "65 attributs expérientiels"))
    hb = pd.read_csv(V / "horberg/Data/OlfactoryDescriptors.csv")
    hs = pd.read_csv(V / "horberg/Data/DescriptorFile_selected.csv")
    ht = pd.read_csv(V / "horberg/Data/DescriptorFile_total.csv")
    out.append(it(len(hb), "lexique", "Hörberg et al. (descripteurs olfactifs)", ["horberg"], "descripteurs",
                  f"OlfactoryDescriptors.csv ; aussi {len(hs)} descripteurs sélectionnés et {len(ht)} candidats "
                  f"(DescriptorFile_total.csv)"))
    out.append(it(len({t.lower() for t in GEMS_TERMS}), "lexique", "GEMS (Zentner et al. 2008)", ["gems"], "termes",
                  "termes relevés à la main dans le PDF (common.GEMS_TERMS)"))
    out.append(it(len(GEOS_TERMS), "lexique", "GEOS (Chrea et al. 2009)", [], "termes",
                  "aucun fichier dans data/vocab : liste saisie à la main (common.GEOS_TERMS)"))
    out.append(it(len(set(MOOD_TERMS)), "lexique", "mots d'humeur musicaux (liste de travail)", [], "termes",
                  f"common.MOOD_TERMS ; vocabulaire d'émotions total (GEMS ∪ GEOS ∪ humeurs) = {len(EMOTION_VOCAB)}"))
    rf = V / "reymore/Timbre-Trait-Profiles_reshaped_with-exclusion.csv"
    bad = rf.exists() and rf.read_text(errors="ignore").lstrip().lower().startswith("<!doctype html")
    out.append(it(0 if bad else -1, "lexique", "Reymore (Timbre Trait Profiles)", ["reymore"], "termes",
                  "fichiers = page HTML de connexion OSF, aucune donnée (à re-télécharger)" if bad else "non compté"))
    return out


def main():
    res = odeurs() + musique() + evaluation() + lexiques()
    (DERIVED / "resume_quantites.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for r in res:
        print(f"[{r['cote']}] {r['type']}: {r['n']} {r['unite']} — {r['detail'][:200]}")


if __name__ == "__main__":
    main()
