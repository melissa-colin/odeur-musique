"""Écrit data/derived/README.md : comptes par source + problèmes connus (notes.md à côté du code)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import DERIVED

HERE = Path(__file__).parent


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    m = pd.read_parquet(DERIVED / "music.parquet",
                        columns=["id", "source", "audio_present", "duration_s", "caption_kind", "va_source",
                                 "emotion_words", "fiche"])
    pres = m.audio_present.astype(str).str.lower().isin(["true", "1"]) if m.audio_present.dtype != bool else m.audio_present
    m = m.assign(pres=pres, h=np.where(pres, m.duration_s.fillna(0), 0) / 3600,
                 emo=m.emotion_words.map(len) > 0)
    g = m.groupby("source").agg(
        lignes=("id", "size"), audio_present=("pres", "sum"), heures_audio=("h", "sum"),
        avec_legende=("caption_kind", lambda s: int((s != "none").sum())),
        legende_humaine=("caption_kind", lambda s: int((s == "human").sum())),
        va_annotees=("va_source", lambda s: int((s == "annot").sum())),
        va_lexique=("va_source", lambda s: int((s == "lexique").sum())),
        avec_mots_emotion=("emo", "sum"),
    ).reset_index()
    tot = g.sum(numeric_only=True).to_dict()
    tot["source"] = "**TOTAL**"
    g = pd.concat([g, pd.DataFrame([tot])], ignore_index=True)
    for c in g.columns:
        if c not in ("source", "heures_audio"):
            g[c] = g[c].astype(int)
    g["heures_audio"] = g.heures_audio.map(lambda x: f"{x:.1f}")

    o = pd.read_parquet(DERIVED / "odeurs.parquet", columns=["id", "source", "type", "accords22", "va_source",
                                                           "emotion_words", "descriptors", "fiche_vide",
                                                           "valence_human", "text"])
    og = o.groupby(["type", "source"]).agg(lignes=("id", "size"),
                                 fiche_non_vide=("fiche_vide", lambda s: int((~s).sum())),
                                 fiche_vide=("fiche_vide", "sum"),
                                 avec_mots=("descriptors", lambda s: int((s.map(len) > 0).sum())),
                                 avec_texte=("text", lambda s: int((s.fillna("") != "").sum())),
                                 avec_accords=("accords22", lambda s: int((s.map(len) > 0).sum())),
                                 valence_humaine=("valence_human", lambda s: int(s.notna().sum())),
                                 va_annot=("va_source", lambda s: int((s == "annot").sum())),
                                 va_lexique=("va_source", lambda s: int((s == "lexique").sum())),
                                 avec_mots_emotion=("emotion_words", lambda s: int((s.map(len) > 0).sum()))).reset_index()
    for c in og.columns[2:]:
        og[c] = og[c].astype(int)
    exf = DERIVED / "exemples_odeurs.json"
    osrc = pd.DataFrame()
    if exf.exists():
        ex = json.loads(exf.read_text())
        osrc = pd.DataFrame([dict(origine=k, items=v["n_items"], avec_mots=v["n_avec_mots"],
                                  en_plus_vs_GS_LF="—" if v["n_en_plus_vs_goodscents_leffingwell"] is None
                                  else v["n_en_plus_vs_goodscents_leffingwell"],
                                  mots_distincts=v["n_mots_distincts"],
                                  valence_humaine=v.get("n_valence_humaine", 0)) for k, v in ex.items()])

    e = pd.read_parquet(DERIVED / "eval.parquet", columns=["id", "dataset", "subset", "audio_present", "duration_s"])
    eg = e.groupby(["dataset", "subset"]).agg(lignes=("id", "size"), audio_present=("audio_present", "sum"),
                                               minutes=("duration_s", lambda s: f"{s.sum() / 60:.1f}")).reset_index()

    emb = []
    for n in ("music", "odeurs"):
        f = DERIVED / f"emb_text_{n}.npy"
        if f.exists():
            a = np.load(f, mmap_mode="r")
            emb.append(f"- `emb_text_{n}.npy` : {a.shape[0]} × {a.shape[1]} float16 (ordre : `emb_text_{n}_ids.txt`)")
        else:
            emb.append(f"- `emb_text_{n}.npy` : pas encore produit")

    notes = (HERE / "notes.md").read_text() if (HERE / "notes.md").exists() else ""
    ex = m.groupby("source").fiche.first()
    md = f"""# data/derived — pré-traitement odeur ↔ musique

Généré par `code/prep/make_readme.py` le {dt.datetime.now():%Y-%m-%d %H:%M}. Code : `code/prep/` (copie de référence
sur la machine locale, synchronisée ici par rsync). Ordre de relance : `build_jmc_index.py` → `build_music.py` →
`build_odeurs.py` (+ `odeurs_extra.py`) → `build_eval.py` → `embed.py` → `make_readme.py` → `resume.py` (tout est relançable ; les durées audio,
l'index JamendoMaxCaps et les embeddings sont mis en cache dans `cache/`).

## Fichiers

- `music.parquet` — {len(m)} lignes, une par fichier/extrait audio d'ENTRAÎNEMENT. Colonnes : id, source, audio_path,
  audio_present, duration_s, caption, caption_kind, tags, emotion_words, valence, arousal, va_source, licence,
  fiche (+ colonnes propres à certaines sources : quadrant, mood_cluster, emotion_scores, lyrics_path, n_raters…).
  Pour EMID et JamendoMaxCaps l'audio est dans un parquet : `audio_path = <fichier.parquet>::<ligne>`
  (colonne struct `audio`/`Audio_Filename`, champ `bytes` = mp3).
- `odeurs.parquet` — {len(o)} lignes, colonne `type` : `parfum` (une ligne par parfum, sources fusionnées),
  `molecule` (id `mol:<CID PubChem>`, colonnes `cid`, `smiles`, fusion de GoodScents, Leffingwell et 11 jeux Pyrfume),
  `matiere` (420 matières premières Scento, id `scento_mat:<id>`, texte = « smell », cible `famille_matiere_scento`),
  `odeur_nommee` (Moss 2016, Dejou 2026 : texte = nom de l'odeur, `valence_human`).
  **Entrée texte = `fiche_entree`** (sans familles ni valence/arousal ; les embeddings sont calculés dessus) ;
  `fiche` = format v2 avec V/A, gardée pour compatibilité (ne pas l'utiliser en entrée si V/A sont des cibles).
  Parfums : `source` = première source (ordre parfumo, perfume_dataset, scento, kaggle_luckyscent, doevent_perfume,
  perfume_occasion), `sources`/`n_sources`, `n_records_by_source` (nombre d'enregistrements fusionnés par source).
  Id : `parfumo:<slug>` si le parfum est dans Parfumo, sinon `<source>:<marque_nom>`. `descriptors` = notes
  (union dédupliquée, ordre des sources), `descriptors_by_source` (JSON), `text` = descriptions concaténées (Scento,
  Luckyscent, doevent, perfume_occasion), `text_by_source` (JSON). Cibles (jamais dans les fiches) : `accords22` /
  `accords_vec` (Parfumo, ordre `parfumo_accords.json`), `famille_doevent` (7), `sousfamille_doevent` (15),
  `fragrances_doevent` (libellé roue des parfums, contient la famille), `famille_scento` ([principale, secondaire],
  14 classes). Autres : `occasion` (perfume_occasion), `saisons_scento`, `moments_scento`, `humeurs_regles` (JSON
  humeur → score, règles perfume-dataset), `emotion_words_by_source`, `emotion_words_hors_entree` (mots d'humeur
  venant seulement des règles, retirés de `fiche_entree`), `rating`/`rating_count` (Parfumo).
  Molécules : `descriptors` = union dédupliquée en minuscules (triée par nombre de sources qui citent le mot),
  `text` = description libre (Arctander). Cibles humaines : `valence_human` ∈ [0,1] (moyenne des sources,
  `valence_human_source`, détail `valence_human_by_source`) et `intensity_human` (PAS de l'arousal).
  `fiche_vide=True` : ni mot ni texte (cible seulement). Versions précédentes : `*.v1.*`, `*.v2.*`.
- `fusion_parfums.json` — comptes de rattachement par source (rattachés à un parfum existant, nouveaux, doublons
  internes, recoupements par source). `resume_quantites.json` — quantités finales par type (cf. `resume.py`).
- `exemples_odeurs.json` — pour chaque origine : 2 exemples réels (nom, SMILES, mots de cette source, texte, valence
  humaine) + comptes (pour les slides).
- `eval.parquet` — jeux d'ÉVALUATION séparés (jamais dans music.parquet). Cibles humaines dans les colonnes `target_*`
  (dictionnaires et listes de textes en JSON).
- Embeddings bge-base-en-v1.5 des fiches (CPU, normalisés L2) :
{chr(10).join(emb)}

## Format des fiches (identique musique / odeurs, en anglais)

`sensory: <tags/descripteurs (≤15) ; légende courte telle quelle si < 40 mots, sinon premières phrases ≤ 40 mots>.
emotion: <mots d'émotion>. valence 0.62, arousal 0.31` — une partie vide est omise des deux côtés.
Mots d'émotion : annotés quand la source en a, sinon extraits des tags/légende avec un vocabulaire d'émotions
(GEMS relevé dans le PDF de Zentner et al. 2008 + GEOS saisi à la main + mots d'humeur courants, cf. `common.py`).
V/A : annotées si disponibles (`va_source=annot`, ramenées dans [0,1] ; pour les molécules, seule la valence est
humaine, l'arousal reste lexique), sinon moyenne NRC VAD v2.1 des termes de la
fiche (unigrammes et expressions ≤ 3 mots, mots-outils exclus), ramenée de [-1,1] à [0,1] (`va_source=lexique`).

Exemples :
{chr(10).join(f'- {s}: `{f}`' for s, f in ex.items())}

## Musique (train)

{table(g)}

## Odeurs

{table(og)}

Par origine (molécules = CID ; « en plus » = absentes de GoodScents ∪ Leffingwell ; sources parfum = parfums\nfusionnés contenant cette source) :

{table(osrc) if len(osrc) else "(exemples_odeurs.json absent)"}

## Évaluation

{table(eg)}

## Problèmes rencontrés / remarques

{notes}
"""
    (DERIVED / "README.md").write_text(md)
    print(md[:3000])


if __name__ == "__main__":
    main()
