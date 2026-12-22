"""Construit data/derived/music.parquet (une ligne par fichier/extrait audio d'entraînement).

Relançable : tout est recalculé depuis les métadonnées ; les durées audio sont mises en cache
(derived/cache/durations.parquet), l'index JamendoMaxCaps aussi (build_jmc_index.py).
Usage : python build_music.py [source ...]   (sans argument : toutes les sources ;
        --concat : réassemble seulement les parties en cache)
"""
from __future__ import annotations

import ast
import collections
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CACHE, DERIVED, MUS, MUSIC_COLUMNS, bytes_duration, clean_tag, dedup,
                    durations, extract_emotions, finalize_rows, jdump, tokens)

NAN = math.nan


def row(**kw):
    base = dict(audio_present=False, duration_s=NAN, caption="", caption_kind="none", tags=[],
                emotion_words=[], valence=NAN, arousal=NAN, va_source="none", licence="")
    base.update(kw)
    return base


def mk(rows, extra_cols=()):
    df = pd.DataFrame(rows)
    for c in MUSIC_COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df


# ---------------------------------------------------------------------------
def song_describer():
    d = MUS / "song_describer"
    cap = pd.read_csv(d / "song_describer.csv")
    rows = []
    for tid, g in cap.groupby("track_id", sort=True):
        g = g.sort_values(["is_valid_subset", "caption_id"], ascending=[False, True])
        p0 = g.path.iloc[0]  # ex. 34/1004034.mp3 ; fichier téléchargé : 34/1004034.2min.mp3
        audio = d / "audio" / p0.replace(".mp3", ".2min.mp3")
        caps = [c.strip() for c in g.caption.tolist() if isinstance(c, str) and c.strip()]
        rows.append(row(id=f"song_describer:{tid}", source="song_describer", audio_path=str(audio),
                        audio_present=audio.exists(), caption=caps[0] if caps else "",
                        caption_kind="human" if caps else "none",
                        all_captions=jdump(caps), licence="captions CC BY-SA 4.0 ; audio MTG-Jamendo (CC, par piste)"))
    return mk(rows)


def musiccaps():
    d = MUS / "musiccaps"
    df = pd.read_csv(d / "musiccaps-public.csv")
    rows = []
    for r in df.itertuples(index=False):
        audio = d / "audio" / f"{r.ytid}.wav"
        aspects = ast.literal_eval(r.aspect_list) if isinstance(r.aspect_list, str) else []
        rows.append(row(id=f"musiccaps:{r.ytid}", source="musiccaps", audio_path=str(audio),
                        audio_present=audio.exists(), caption=r.caption, caption_kind="human",
                        tags=dedup(aspects), segment=f"{r.start_s}-{r.end_s}",
                        licence="captions CC BY-SA 4.0 ; audio YouTube"))
    return mk(rows)


def mtg_jamendo():
    d = MUS / "mtg_jamendo"
    mood = _read_mtg_tsv(d / "autotagging_moodtheme.tsv")
    alltags = _read_mtg_tsv(MUS.parent.parent / "mtg-jamendo-dataset/data/autotagging.tsv")
    tagmap = dict(zip(alltags.TRACK_ID, alltags.TAGS))
    rows = []
    for r in mood.itertuples(index=False):
        audio = d / "audio" / r.PATH
        tags = tagmap.get(r.TRACK_ID, r.TAGS)
        mood_tags = [t.split("---", 1)[1] for t in r.TAGS if t.startswith("mood/theme---")]
        other = [t.split("---", 1)[1] for t in tags if not t.startswith("mood/theme---")]
        rows.append(row(id=f"mtg_jamendo:{r.TRACK_ID}", source="mtg_jamendo", audio_path=str(audio),
                        audio_present=audio.exists(), duration_s=float(r.DURATION),
                        tags=dedup(other + mood_tags), mood_tags=jdump(mood_tags),
                        licence="CC (par piste, Jamendo)"))
    return mk(rows)


def _read_mtg_tsv(path):
    recs = []
    with open(path) as fh:
        next(fh)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            recs.append((p[0], p[3], p[4], p[5:]))
    return pd.DataFrame(recs, columns=["TRACK_ID", "PATH", "DURATION", "TAGS"])


def wikimute():
    d = MUS / "wikimute"
    df = pd.read_csv(d / "all.csv")
    rows = []
    for url, g in df.groupby("audio_url", sort=True):
        fname = url.rsplit("/", 1)[1]
        audio = d / "audio" / fname
        aspects, sents = [], []
        for a, s in zip(g.aspects, g.sentences):
            aspects += ast.literal_eval(a) if isinstance(a, str) else []
            sents += ast.literal_eval(s) if isinstance(s, str) else []
        sents = list(dict.fromkeys(x.strip() for x in sents if x.strip()))
        caption = ". ".join(s.rstrip(".") for s in sents)
        rows.append(row(id=f"wikimute:{fname}", source="wikimute", audio_path=str(audio),
                        audio_present=audio.exists() and audio.stat().st_size > 0,
                        caption=caption, caption_kind="human" if caption else "none",
                        tags=dedup(aspects), video=fname.lower().endswith(".ogv"),
                        licence="texte Wikipédia CC BY-SA ; audio Wikimedia Commons (licence par fichier)"))
    return mk(rows)


def magnatagatune():
    d = MUS / "magnatagatune"
    ann = pd.read_csv(d / "annotations_final.csv", sep="\t")
    tagcols = [c for c in ann.columns if c not in ("clip_id", "mp3_path")]
    lp = pd.concat([pd.read_parquet(f) for f in glob.glob(str(MUS / "lp_musiccaps/mtt/data/*.parquet"))])
    lp = lp.drop_duplicates("track_id").set_index("track_id")
    rows = []
    mat = ann[tagcols].to_numpy()
    for i, r in enumerate(ann[["clip_id", "mp3_path"]].itertuples(index=False)):
        audio = d / "mp3" / r.mp3_path
        tags = [tagcols[j] for j in np.nonzero(mat[i])[0]]
        cap, kind = "", "none"
        key = str(r.clip_id)
        if key in lp.index and isinstance(lp.at[key, "caption_summary"], str) and lp.at[key, "caption_summary"].strip():
            cap, kind = lp.at[key, "caption_summary"], "generated"
        rows.append(row(id=f"magnatagatune:{r.clip_id}", source="magnatagatune", audio_path=str(audio),
                        audio_present=audio.exists() and audio.stat().st_size > 0,
                        caption=cap, caption_kind=kind, tags=dedup(tags),
                        licence="audio Magnatune CC BY-NC-SA ; légendes LP-MusicCaps (MIT)"))
    return mk(rows)


def mirex_like():
    d = MUS / "mirex_like/dataset"
    cats = [l.strip() for l in open(d / "categories.txt", encoding="latin-1")]
    clus = [l.strip() for l in open(d / "clusters.txt", encoding="latin-1")]
    rows = []
    for i, (cat, cl) in enumerate(zip(cats, clus), start=1):
        sid = f"{i:03d}"
        audio = d / "Audio" / f"{sid}.mp3"
        lyr = d / "Lyrics" / f"{sid}.txt"
        if cat.lower().startswith("amiable"):
            emo = ["amiable", "good-natured"]
        elif cat == "Agressive":
            emo = ["aggressive"]
        else:
            emo = [w.strip() for w in cat.replace(" - ", "/").split("/") if w.strip()]
        rows.append(row(id=f"mirex_like:{sid}", source="mirex_like", audio_path=str(audio),
                        audio_present=audio.exists(), emotion_words=dedup(emo),
                        mood_cluster=cl, lyrics_path=str(lyr) if lyr.exists() else "",
                        licence="non précisé (voir mir.dei.uc.pt)"))
    return mk(rows)


def fourq():
    d = MUS / "4q"
    m = pd.read_csv(d / "panda_dataset_taffc_metadata.csv")
    rows = []
    for r in m.itertuples(index=False):
        audio = d / r.Quadrant / f"{r.Song}.mp3"
        moods = [x.strip() for x in str(r.MoodsStrSplit).split(";") if x.strip() and x != "nan"]
        genres = [x.strip() for x in str(r.GenresStr).split(";") if x.strip() and x != "nan"]
        rows.append(row(id=f"4q:{r.Song}", source="4q", audio_path=str(audio), audio_present=audio.exists(),
                        tags=dedup(genres), emotion_words=dedup(moods), quadrant=r.Quadrant,
                        licence="non précisé (voir mir.dei.uc.pt)"))
    return mk(rows)


def merge():
    d = MUS / "merge"
    m = pd.read_csv(d / "MERGE_Audio_Complete/merge_audio_complete_metadata.csv")
    av = pd.read_csv(d / "MERGE_Audio_Complete/merge_audio_complete_av_values.csv").set_index("Song")
    bim = pd.read_csv(d / "MERGE_Bimodal_Complete/merge_bimodal_complete_metadata.csv")
    a2l = dict(zip(bim.Audio_Song, bim.Lyric_Song))
    lyr_files = {}
    for f in glob.glob(str(d / "MERGE_Lyrics_Complete/Q*/*.txt")):
        lyr_files.setdefault(Path(f).stem.split("-")[0], f)

    def split(x):
        return [t.strip() for t in str(x).split(",") if t.strip() and str(x) != "nan"]

    rows = []
    for r in m.itertuples(index=False):
        audio = d / "MERGE_Audio_Complete" / r.Quadrant / f"{r.Song}.mp3"
        moods = split(r.MoodsAll) or split(r.Moods)
        moods = [w for x in moods for w in x.split("/")]
        tags = split(r.Genres) + split(r.Styles) + split(r.Themes)
        lp = lyr_files.get(a2l.get(r.Song, ""), "")
        rows.append(row(id=f"merge:{r.Song}", source="merge", audio_path=str(audio),
                        audio_present=audio.exists(), tags=dedup(tags), emotion_words=dedup(moods),
                        valence=float(av.at[r.Song, "Valence"]), arousal=float(av.at[r.Song, "Arousal"]),
                        va_source="annot", quadrant=r.Quadrant, lyrics_path=lp, allmusic_id=r[2],
                        licence="CC BY 4.0 (annotations, Zenodo 13939205) ; audio extraits AllMusic"))
    return mk(rows)


def deam():
    d = MUS / "deam"
    a = d / "annotations/annotations averaged per song/song_level"
    s1 = pd.read_csv(a / "static_annotations_averaged_songs_1_2000.csv", skipinitialspace=True)
    s2 = pd.read_csv(a / "static_annotations_averaged_songs_2000_2058.csv", skipinitialspace=True)
    s = pd.concat([s1[["song_id", "valence_mean", "arousal_mean"]], s2[["song_id", "valence_mean", "arousal_mean"]]])
    import csv

    genre = {}  # colonne Genre : 2013 -> 7e, 2014 -> 5e, 2015 -> 6e (lignes de longueur variable)
    for fname, col in (("metadata_2013.csv", 6), ("metadata_2014.csv", 4), ("metadata_2015.csv", 5)):
        with open(d / "metadata" / fname, encoding="utf-8", errors="ignore") as fh:
            rd = csv.reader(fh)
            next(rd)
            for rec in rd:
                if rec and rec[0].strip().isdigit() and len(rec) > col:
                    genre[int(rec[0])] = rec[col].strip()
    rows = []
    for r in s.itertuples(index=False):
        sid = int(r.song_id)
        audio = d / "MEMD_audio" / f"{sid}.mp3"
        g = genre.get(sid, "")
        tags = [t for t in re.split(r"[-/]", g) if t and t.lower() != "nan"]
        rows.append(row(id=f"deam:{sid}", source="deam", audio_path=str(audio), audio_present=audio.exists(),
                        tags=dedup(tags), valence=(r.valence_mean - 1) / 8, arousal=(r.arousal_mean - 1) / 8,
                        va_source="annot", licence="audio FMA/Jamendo/medleyDB (CC) ; annotations DEAM"))
    return mk(rows)


def pmemo():
    d = MUS / "pmemo/PMEmo/PMEmo2019"
    s = pd.read_csv(d / "annotations/static_annotations.csv")
    meta = pd.read_csv(d / "metadata.csv").set_index("musicId")
    rows = []
    for r in s.itertuples(index=False):
        mid = int(r.musicId)
        audio = d / "chorus" / f"{mid}.mp3"
        com = d / "comments/soundcloud" / f"{mid}.txt"
        emo = []
        if com.exists():
            cnt = collections.Counter()
            for line in open(com, encoding="utf-8", errors="ignore"):
                cnt.update(set(extract_emotions([line])))
            emo = [w for w, c in cnt.most_common(5) if c >= 2]
        lyr = d / "lyrics" / f"{mid}.lrc"
        rows.append(row(id=f"pmemo:{mid}", source="pmemo", audio_path=str(audio), audio_present=audio.exists(),
                        valence=float(r[2]), arousal=float(r[1]), va_source="annot",
                        emotion_words=emo, emotion_from="comments_soundcloud" if emo else "",
                        comments_path=str(com) if com.exists() else "",
                        lyrics_path=str(lyr) if lyr.exists() else "",
                        licence="non précisé (PMEmo, usage recherche)"))
    return mk(rows)


GEMS9 = ["amazement", "solemnity", "tenderness", "nostalgia", "calmness", "power",
         "joyful_activation", "tension", "sadness"]


def emotify():
    d = MUS / "emotify"
    df = pd.read_csv(d / "data.csv", skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    offs = {"classical": 0, "rock": 100, "electronic": 200, "pop": 300}
    rows = []
    for tid, g in df.groupby("track id"):
        genre = g.genre.iloc[0].strip()
        audio = d / genre / f"{int(tid) - offs[genre]}.mp3"
        share = g[GEMS9].mean()
        emo = [e for e in GEMS9 if share[e] >= 0.5]
        if not emo:
            emo = [e for e in GEMS9 if share[e] == share.max()]
        rows.append(row(id=f"emotify:{int(tid)}", source="emotify", audio_path=str(audio),
                        audio_present=audio.exists(), tags=[genre],
                        emotion_words=[e.replace("_", " ") for e in emo],
                        emotion_scores=jdump({e: round(float(share[e]), 3) for e in GEMS9}),
                        n_raters=len(g), licence="non précisé (Emotify, usage recherche)"))
    return mk(rows)


def cal500():
    d = MUS / "cal500"
    n = d / "noAudioFeatures"
    vocab = [l.strip() for l in open(n / "vocab.txt")]
    names = [l.strip() for l in open(n / "songNames.txt")]
    hard = np.loadtxt(n / "hardAnnotations.txt", delimiter=",")
    soft = np.loadtxt(n / "softAnnotations.txt", delimiter=",")
    vi = {v: i for i, v in enumerate(vocab)}

    def nice(v):
        cat, _, rest = v.partition("-")
        rest = rest.replace("Best-", "").replace("_", " ").replace("-Solo", " solo")
        rest = re.sub(r"\s+", " ", rest).strip(" -").lower()
        if cat == "Vocals":
            rest = "vocals " + rest
        return rest

    skip = {"Song-Like", "Song-Recommend"}
    rows = []
    for k, nm in enumerate(names):
        audio = d / "CAL500_32kps" / f"{nm}.mp3"
        tags, emo = [], []
        for v, i in vi.items():
            if v.startswith("NOT-") or v in skip or v.startswith("Usage-"):
                continue
            if v.startswith("Emotion-"):
                neg = vi.get("NOT-" + v)
                if soft[k, i] >= 0.5 and (neg is None or soft[k, i] > soft[k, neg]):
                    emo += [w.strip() for w in nice(v).split("/")]
            elif hard[k, i] == 1:
                tags.append(nice(v))
        rows.append(row(id=f"cal500:{nm}", source="cal500", audio_path=str(audio), audio_present=audio.exists(),
                        tags=dedup(tags), emotion_words=dedup(emo),
                        licence="non précisé (CAL500, usage recherche)"))
    return mk(rows)


def emid():
    import pyarrow.parquet as pq

    d = MUS / "emid"
    files = sorted(glob.glob(str(d / "data/*.parquet")))
    cf = CACHE / "emid_index.parquet"
    if cf.exists() and "nbytes" in pq.read_schema(cf).names:
        idx = pd.read_parquet(cf)
    else:
        recs = []
        for f in files:
            t = pq.read_table(f, columns=["Audio_Filename", "genre", "feeling", "is_original_clip"])
            for i, r in enumerate(t.to_pylist()):
                a = r["Audio_Filename"]
                nb = len(a.get("bytes") or b"")
                recs.append((f, i, a["path"], bytes_duration(a["bytes"]) if nb else NAN, nb,
                             r["genre"], r["feeling"], r["is_original_clip"]))
        idx = pd.DataFrame(recs, columns=["parquet", "row", "fname", "duration", "nbytes", "category",
                                          "feeling", "orig"])
        CACHE.mkdir(parents=True, exist_ok=True)
        idx.to_parquet(cf, index=False)
    pat = re.compile(r"(\d+)%\s*([^%]+?)(?=,\s*\d+%|$)")
    # nom de chaque catégorie A-M (non documenté dans le dépôt) : sentiment dont le % moyen est le plus
    # au-dessus de sa moyenne globale parmi les clips de la catégorie (déduit des données).
    pct = collections.defaultdict(lambda: collections.defaultdict(list))
    terms = set()
    for cat, feel in zip(idx.category, idx.feeling):
        dct = {t.strip(" ,"): int(p) for p, t in pat.findall(feel or "")}
        terms.update(dct)
        pct[cat]["__n__"].append(1)
        for t, p in dct.items():
            pct[cat][t].append(p)
    ncat = {c: len(v["__n__"]) for c, v in pct.items()}
    ntot = sum(ncat.values())
    glob_mean = {t: sum(sum(pct[c].get(t, [])) for c in pct) / ntot for t in terms}
    catname = {}
    for c in pct:
        score = {t: sum(pct[c].get(t, [])) / ncat[c] - glob_mean[t] for t in terms}
        catname[c] = max(score, key=score.get)
    rows = []
    for r in idx.itertuples(index=False):
        m = [(int(p), t.strip(" ,")) for p, t in pat.findall(r.feeling or "")]
        sel = [t for p, t in m if p >= 25] or [t for p, t in m[:1]]
        emo = [w.strip() for t in sel for w in t.split(",")]
        rows.append(row(id=f"emid:{r.fname}", source="emid", audio_path=f"{r.parquet}::{r.row}",
                        audio_present=r.nbytes > 0, duration_s=r.duration, emotion_words=dedup(emo),
                        emid_category=f"{r.category} ({catname.get(r.category, '?')})",
                        feeling_raw=r.feeling, is_original_clip=bool(r.orig),
                        licence="CC BY-NC-SA 4.0"))
    print("[emid] catégories :", catname)
    return mk(rows)


def merp():
    d = MUS / "merp"
    filt = pd.read_parquet(d / "annotations_filtered.parquet", columns=["rater_id", "song_id"])
    keep = set(zip(filt.rater_id, filt.song_id))
    raw = pd.read_parquet(d / "annotations_raw.parquet")
    raw = raw[[(a, b) in keep for a, b in zip(raw.rater_id, raw.song_id)]]
    raw = raw.assign(v=raw.valence.map(lambda x: float(np.mean(x))), a=raw.arousal.map(lambda x: float(np.mean(x))))
    agg = raw.groupby("song_id")[["v", "a"]].mean()
    nr = raw.groupby("song_id").size()
    rows = []
    for f in sorted(glob.glob(str(d / "audio/*.wav"))):
        sid = Path(f).stem
        v, a = (agg.at[sid, "v"], agg.at[sid, "a"]) if sid in agg.index else (NAN, NAN)
        rows.append(row(id=f"merp:{sid}", source="merp", audio_path=f, audio_present=True,
                        valence=(v + 1) / 2, arousal=(a + 1) / 2, va_source="annot" if not math.isnan(v) else "none",
                        n_raters=int(nr.get(sid, 0)), licence="annotations CC BY 4.0 ; audio FMA (CC, par piste)"))
    return mk(rows)


def soundtracks():
    d = MUS / "soundtracks"
    s2 = pd.read_csv(d / "mean_ratings_set2.csv", encoding="utf-8-sig", dtype={"Number": str})
    s1 = pd.read_csv(d / "mean_ratings_set1.csv", encoding="utf-8-sig", dtype={"number": str})
    t1 = pd.read_csv(d / "set1_tracklist.csv", dtype={"Nro": str}).set_index("Nro")
    linked = set(s2.link.astype(int))
    disc = ["anger", "fear", "happy", "sad", "tender"]
    rows = []

    def emos(r):
        sc = {e: float(r[e]) for e in disc}
        sel = [e for e in disc if sc[e] >= 5.0] or [max(sc, key=sc.get)]
        return sel, sc

    for _, r in s2.rename(columns=str.lower).iterrows():
        audio = d / "set2" / f"{r.number}.mp3"
        sel, sc = emos(r)
        rows.append(row(id=f"soundtracks:set2_{r.number}", source="soundtracks", audio_path=str(audio),
                        audio_present=audio.exists(), tags=["film soundtrack"], emotion_words=sel,
                        valence=(r.valence - 1) / 8, arousal=(r.energy - 1) / 8, va_source="annot",
                        emotion_scores=jdump(sc | {"tension": float(r.tension), "beauty": float(r.beauty)}),
                        target=r.target, licence="non précisé (OSF p6vkg, usage recherche)"))
    for _, r in s1.iterrows():
        if int(r.number) in linked:
            continue  # même extrait que dans Set 2 (colonne link) : on garde la version Set 2
        audio = d / "Set1" / f"{r.number}.mp3"
        sel, sc = emos(r)
        rows.append(row(id=f"soundtracks:set1_{r.number}", source="soundtracks", audio_path=str(audio),
                        audio_present=audio.exists(), tags=["film soundtrack"], emotion_words=sel,
                        valence=(r.valence - 1) / 8, arousal=(r.energy - 1) / 8, va_source="annot",
                        emotion_scores=jdump(sc | {"tension": float(r.tension)}), target=r.TARGET,
                        licence="non précisé (OSF p6vkg, usage recherche)"))
    return mk(rows)


def jamendomaxcaps():
    from build_jmc_index import build_captions, build_index, build_meta

    idx = build_index()
    n_dup = int(idx.track_id.duplicated().sum())
    if n_dup:  # même piste stockée deux fois (lignes consécutives d'un parquet) : on garde la 1re
        print(f"[jmc] {n_dup} doublons de track_id ignorés")
        idx = idx.drop_duplicates("track_id", keep="first")
    meta = build_meta().set_index("track_id")
    caps = build_captions()
    capd = {}
    if caps is not None:
        for tid, g in caps.groupby("track_id"):
            g = g.sort_values("start_time")
            capd[tid] = g.caption.tolist()
    rows = []
    for r in idx.itertuples(index=False):
        tid = str(r.track_id)
        m = meta.loc[tid] if tid in meta.index else None
        tags, dur, lic = [], NAN, "CC BY-SA 3.0 (dataset) ; licence par piste inconnue"
        if m is not None:
            tags = list(m.genres) + list(m.instruments) + list(m.vartags)
            if m.vocalinstrumental:
                tags.append(m.vocalinstrumental)
            if m.speed:
                tags.append(f"{m.speed} tempo")
            if m.acousticelectric:
                tags.append(m.acousticelectric)
            dur = float(m.duration) if m.duration else NAN
            lic = m.license_ccurl or lic
        cl = capd.get(tid, [])
        rows.append(row(id=f"jamendomaxcaps:{tid}", source="jamendomaxcaps", audio_path=f"{r.parquet}::{r.row}",
                        audio_present=True, duration_s=dur, caption=cl[0] if cl else "",
                        caption_kind="generated" if cl else "none", all_captions=jdump(cl) if cl else "",
                        tags=dedup(tags), licence=lic, has_meta=m is not None))
    return mk(rows)


SOURCES = {
    "song_describer": song_describer, "musiccaps": musiccaps, "mtg_jamendo": mtg_jamendo,
    "wikimute": wikimute, "magnatagatune": magnatagatune, "mirex_like": mirex_like, "4q": fourq,
    "merge": merge, "deam": deam, "pmemo": pmemo, "emotify": emotify, "cal500": cal500, "emid": emid,
    "merp": merp, "soundtracks": soundtracks, "jamendomaxcaps": jamendomaxcaps,
}
# durée lue dans les métadonnées (fichier absent ou dans un parquet) : pas de lecture audio
DURATION_FROM_META = {"mtg_jamendo", "emid", "jamendomaxcaps"}


def main(names):
    DERIVED.mkdir(parents=True, exist_ok=True)
    parts_dir = CACHE / "music_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        print(f"[music] {name} ...", flush=True)
        df = SOURCES[name]()
        if name not in DURATION_FROM_META:
            paths = df.loc[df.audio_present.astype(bool), "audio_path"].tolist()
            dur = durations(paths)
            df["duration_s"] = [dur.get(p, NAN) if ok else NAN for p, ok in zip(df.audio_path, df.audio_present)]
        df = finalize_rows(df)
        df.to_parquet(parts_dir / f"{name}.parquet", index=False)
        print(f"[music] {name}: {len(df)} lignes, audio {int(df.audio_present.sum())}", flush=True)
    parts = [pd.read_parquet(parts_dir / f"{n}.parquet") for n in SOURCES if (parts_dir / f"{n}.parquet").exists()]
    allm = pd.concat(parts, ignore_index=True)
    extra = [c for c in allm.columns if c not in MUSIC_COLUMNS + ["fiche"]]
    allm = allm[MUSIC_COLUMNS + ["fiche"] + extra]
    for c in extra:
        vals = allm[c].dropna()
        if len(vals) and vals.map(lambda x: isinstance(x, (bool, np.bool_))).all():
            allm[c] = allm[c].astype("boolean")  # booléen nullable (NA hors de la source concernée)
        elif not pd.api.types.is_numeric_dtype(allm[c]) and not pd.api.types.is_bool_dtype(allm[c]):
            allm[c] = allm[c].map(lambda x: "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x))
    assert allm.id.is_unique, allm.id[allm.id.duplicated()].head()
    allm.to_parquet(DERIVED / "music.parquet", index=False)
    print(f"[music] total {len(allm)} lignes -> {DERIVED / 'music.parquet'}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--concat"]:  # ne refait que l'assemblage des parties déjà calculées
        main([])
    else:
        main(args or list(SOURCES))
