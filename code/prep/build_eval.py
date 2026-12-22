"""Construit data/derived/eval.parquet : jeux d'ÉVALUATION (jamais mélangés au train).

Une ligne par extrait audio (plus, pour diatonic_scent_imagery Exp. 1, des lignes de référence
« fragrance_ref » sans audio : profils des 14 familles de parfum notés par les mêmes sujets).
Les cibles humaines sont dans des colonnes explicites target_* ; les dictionnaires / listes de
textes sont sérialisés en JSON.
"""
from __future__ import annotations

import collections
import math
import re

import numpy as np
import pandas as pd

from common import DATA, DERIVED, durations, jdump

OM = DATA / "odeur_musique"
G = DATA / "gout"
NAN = math.nan
MODES = ["Ionian", "Dorian", "Phrygian", "Lydian", "Mixolydian", "Aeolian", "Locrian"]


def _txt(x):
    return isinstance(x, str) and x.strip() and x.strip().lower() not in ("nan",)


def diatonic():
    d = OM / "diatonic_scent_imagery"
    rows = []
    # --- Expérience 1 : différentiels sémantiques + texte libre, mélodies ET familles de parfum
    x = pd.read_excel(d / "Exp1.xlsx")
    oq = pd.read_excel(d / "Exp1 Open Question.xlsx", header=1)
    stims = sorted({re.match(r"Attributes([A-Za-z]+)_", c).group(1) for c in x.columns if c.startswith("Attributes")})
    sem_cols = {c[len("Semantic"):]: c for c in x.columns if c.startswith("Semantic")}
    mode_alias = {"Lorian": "Locrian"}  # coquille dans les en-têtes de colonnes

    def best(keys, stim):
        """Clé la plus proche (plus long préfixe commun, puis longueur la plus proche)."""
        import os.path
        sc = [(len(os.path.commonprefix([k.lower(), stim.lower()])), -abs(len(k) - len(stim)), k) for k in keys]
        sc = max(sc) if sc else (0, 0, None)
        return sc[2] if sc[0] >= 4 else None

    def sem_col(stim):
        k = best(sem_cols, stim)
        return sem_cols[k] if k else None

    oq_stim = {s.replace("_", "").lower(): s for s in oq.Stimulus.dropna().unique()}
    for stim in stims:
        attrs = {c.split("_", 1)[1]: round(float(x[c].mean()), 3) for c in x.columns
                 if c.startswith(f"Attributes{stim}_")}
        name = mode_alias.get(stim, stim)
        is_mode = name in MODES
        sc = sem_col(stim)
        texts = [str(t).strip() for t in x[sc].tolist() if _txt(t)] if sc else []
        k2 = best(oq_stim, name)
        key = oq_stim[k2] if k2 else None
        sub = oq[oq.Stimulus == key] if key else oq.iloc[0:0]
        words = collections.Counter(str(w).strip().lower() for w in sub.Word if _txt(w))
        themes = collections.Counter(str(t).strip() for t in sub.Theme if _txt(t))
        audio = d / "Melodies/Exp 1 Melodies" / (
            f"{'Myxolydian' if name == 'Mixolydian' else name} Melody Exp1.mp3") if is_mode else None
        rows.append(dict(
            id=f"diatonic_scent_imagery:exp1_{name if is_mode else 'fragrance_' + stim}",
            dataset="diatonic_scent_imagery", subset="exp1" if is_mode else "exp1_fragrance_ref",
            stimulus=name, audio_path=str(audio) if audio else "",
            audio_present=bool(audio and audio.exists()),
            target_attributes=jdump(attrs), target_texts=jdump(texts),
            target_words=jdump(dict(words.most_common())), target_themes=jdump(dict(themes.most_common())),
            n_raters=int(x[f"Attributes{stim}_Dislike/Like"].notna().sum()) if f"Attributes{stim}_Dislike/Like" in x else 0,
        ))
    # --- Expérience 2 : famille / sous-famille de parfum choisie pour chaque mélodie
    e = pd.read_excel(d / "Exp2.xlsx")
    for name in MODES:
        fam = e[f"Family_{name}"].dropna().astype(str).str.strip()
        sub = e[f"SubFamily_{name}"].dropna().astype(str).str.strip()
        audio = d / "Melodies/Exp 2 Melodies" / f"{name} Melody Exp2.mp3"
        fc = fam.value_counts()
        rows.append(dict(
            id=f"diatonic_scent_imagery:exp2_{name}", dataset="diatonic_scent_imagery", subset="exp2",
            stimulus=name, audio_path=str(audio), audio_present=audio.exists(),
            target_family_votes=jdump(fc.to_dict()), target_subfamily_votes=jdump(sub.value_counts().to_dict()),
            target_family_top=fc.index[0] if len(fc) else "", n_raters=int(len(fam)),
        ))
    return rows


def seeing_scent():
    d = OM / "seeing_scent_in_sound"
    y = pd.read_excel(d / "Data Seeing Sound in Scent.xlsx")
    y.columns = [c.replace("Smell_ ", "Smell_") for c in y.columns]
    rows = []
    for name in MODES:
        audio = d / "Audio Excerpts" / f"{name}.mp3"
        smell = [str(t).strip() for t in y[f"Smell_{name}"] if _txt(t)]
        vis = [str(t).strip() for t in y[f"Visual_{name}"] if _txt(t)]
        rows.append(dict(
            id=f"seeing_scent_in_sound:{name}", dataset="seeing_scent_in_sound", subset="study1",
            stimulus=name, audio_path=str(audio), audio_present=audio.exists(),
            target_texts=jdump(smell), target_visual_texts=jdump(vis), n_raters=len(smell),
        ))
    return rows


def taste_affect():
    d = G / "taste_affect"
    raw = pd.read_excel(d / "Supp_File_1_Subjective norms.xlsx", header=None)
    top, sub = raw.iloc[0].tolist(), raw.iloc[1].tolist()
    cols, cur = [], None
    for t, s in zip(top, sub):
        if isinstance(t, str) and t.strip():
            cur = t.strip()
        cols.append(f"{cur}|{s}" if isinstance(s, str) else str(cur))
    data = raw.iloc[2:].copy()
    data.columns = cols
    titles = pd.read_excel(d / "Supp_File_4_Soundtracks.xlsx").set_index("Item")
    adir = d / "Taste & Affect Music Database Soundtracks/Taste Affect Music Database_OSF"
    rows = []
    for _, r in data.iterrows():
        try:
            sid = int(r.iloc[0])
        except (TypeError, ValueError):
            continue
        audio = adir / f"{sid}.mp3"
        rec = dict(id=f"taste_affect:{sid}", dataset="taste_affect", subset="norms", stimulus=str(sid),
                   audio_path=str(audio), audio_present=audio.exists())
        for taste in ("Sweet", "Bitter", "Sour", "Salty"):
            rec[f"target_{taste.lower()}_pct"] = float(r[f"{taste}|%"])
        for c in ("Joy", "Sadness", "Surprise", "Fear", "Anger", "Valence (P)", "Arousal (P)",
                  "Familiarity", "Valence (F)", "Arousal (F)"):
            k = c.lower().replace(" (p)", "_perceived").replace(" (f)", "_felt")
            rec[f"target_{k}_raw"] = float(r[f"{c}|Mean"])
        if sid in titles.index:
            rec["title"] = f"{titles.at[sid, 'Title']} — {titles.at[sid, 'Author']}"
        rows.append(rec)
    return rows


SONIC_COLS = ["sweet", "bitter", "salty", "sour", "spicy", "hot", "cold", "happy", "sad", "anger",
              "disgust", "fear", "surprise"]


def sonic_seasoning():
    d = G / "sonic_seasoning"
    s = pd.read_parquet(d / "data/train-00000-of-00001.parquet")
    rows = []
    for r in s.itertuples(index=False):
        audio = d / r.audio_path
        rec = dict(id=f"sonic_seasoning:{r.id}", dataset="sonic_seasoning", subset=r.source,
                   stimulus=r.id, audio_path=str(audio), audio_present=audio.exists(),
                   split=r.split, paper=r.paper or "", prompt=r.prompt or "")
        for c in SONIC_COLS:
            rec[f"target_{c}"] = float(getattr(r, c)) if getattr(r, c) is not None else NAN
        if r.source == "tasty-musicgen":
            rec["overlap"] = "mêmes clips et notes que crosscultural_taste (dataset.csv)"
        elif isinstance(r.paper, str) and r.paper.startswith("Guedes2023"):
            rec["overlap"] = "clip de taste_affect (Guedes 2023)"
        rows.append(rec)
    return rows


def crosscultural():
    d = G / "crosscultural_taste/cross-cultural-sonic-seasoning-data-and-code"
    agg = pd.read_csv(d / "data/dataset.csv")
    coh = pd.read_csv(d / "results/cohort_song_ratings.csv")
    rows = []
    for r in agg.itertuples(index=False):
        # audio absent de l'archive Zenodo ; mêmes clips que sonic_seasoning tasty-musicgen (notes identiques)
        audio = G / "sonic_seasoning/audio" / f"tasty-musicgen_{r.song_id}.wav"
        rec = dict(id=f"crosscultural_taste:{r.song_id}", dataset="crosscultural_taste", subset="aggregated",
                   stimulus=r.song_id, prompt=r.song_id.split("_")[0], audio_path=str(audio),
                   audio_present=audio.exists(),
                   overlap="audio pris dans sonic_seasoning (tasty-musicgen), notes agrégées identiques")
        for c in SONIC_COLS:
            if hasattr(r, c):
                rec[f"target_{c}"] = float(getattr(r, c))
        by = {}
        for g in coh[coh.song_id == r.song_id].itertuples(index=False):
            by[g.group] = {c: round(float(getattr(g, c)), 4) for c in SONIC_COLS if hasattr(g, c)} | {"n_raters": int(g.n_raters)}
        rec["target_by_cohort_z"] = jdump(by)
        rows.append(rec)
    return rows


def main():
    rows = diatonic() + seeing_scent() + taste_affect() + sonic_seasoning() + crosscultural()
    df = pd.DataFrame(rows)
    paths = df.loc[df.audio_present.astype(bool), "audio_path"].tolist()
    dur = durations(paths)
    df["duration_s"] = [dur.get(p, NAN) if ok else NAN for p, ok in zip(df.audio_path, df.audio_present)]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else v)
    first = ["id", "dataset", "subset", "stimulus", "audio_path", "audio_present", "duration_s"]
    df = df[first + [c for c in df.columns if c not in first]]
    assert df.id.is_unique
    df.to_parquet(DERIVED / "eval.parquet", index=False)
    print(df.groupby(["dataset", "subset"]).agg(n=("id", "size"), audio=("audio_present", "sum")))


if __name__ == "__main__":
    main()
