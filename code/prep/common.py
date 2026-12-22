"""Outils partagés : chemins, lexique NRC VAD, vocabulaire d'émotions, fiches texte, durées audio.

Les fiches ont le même format côté musique et côté odeurs :
    "sensory: <mots sensoriels>. emotion: <mots d'émotion>. valence 0.62, arousal 0.31"
(une partie vide est omise, des deux côtés).
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/data1/mcolin006/odeur-musique")
DATA = BASE / "data"
MUS = DATA / "musique"
DERIVED = DATA / "derived"
CACHE = DERIVED / "cache"
FFMPEG = BASE / "venv/bin/ffmpeg"
NRC_DIR = DATA / "vocab/nrc_vad/NRC-VAD-Lexicon-v2.1"

MUSIC_COLUMNS = [
    "id", "source", "audio_path", "audio_present", "duration_s", "caption", "caption_kind",
    "tags", "emotion_words", "valence", "arousal", "va_source", "licence",
]

# ---------------------------------------------------------------------------
# Vocabulaire d'émotions
# ---------------------------------------------------------------------------
# GEMS : termes de la Table 1 et de l'annexe A (GEMS-40 / GEMS-33) de Zentner, Grandjean &
# Scherer (2008), relevés dans data/vocab/gems/*.pdf.
GEMS_TERMS = [t.strip() for t in """
happy, filled with wonder, wonder, allured, dazzled, moved, admiring, inspired, transcendence,
spirituality, spiritual, thrills, fascinated, overwhelmed, in love, sensual, affectionate, tender,
mellowed, sentimental, dreamy, nostalgic, melancholic, calm, relaxed, serene, soothed, meditative,
energetic, triumphant, fiery, strong, heroic, stimulated, joyful, animated, amused, bouncy,
feel like dancing, agitated, nervous, tense, impatient, irritated, sad, sorrowful, tearful,
softened up, elated, radiant, content, excited, active, disinhibited, proud, desirous, languorous,
ecstatic, mystical, illuminated, anxious, anguished, frightened, angry, revolted, depressed, amazed,
impressed, goose bumps, tenderness, nostalgia, peacefulness, power, tension, sadness, amazement,
solemnity, calmness, joyful activation
""".replace("\n", " ").split(",") if t.strip()]
# GEOS (Geneva Emotion and Odor Scale, Chrea et al. 2009) : aucun fichier dans data/vocab, liste
# saisie à la main à partir des 6 dimensions publiées (à vérifier contre l'article).
GEOS_TERMS = [
    "happiness", "well-being", "pleasantly surprised", "disgusted", "irritated",
    "unpleasantly surprised", "romantic", "desire", "in love", "sensual", "relaxed", "serene",
    "reassured", "energetic", "invigorated", "clean", "refreshed", "nostalgic", "amusement",
    "mouth-watering", "longing",
]
# Mots d'humeur courants dans les tags musicaux (MTG-Jamendo mood/theme, AllMusic, CAL500,
# MusicCaps) : liste de travail, volontairement restreinte aux mots clairement affectifs.
MOOD_TERMS = """
aggressive angry anger anxious bittersweet brooding cheerful comforting confident dark depressing
dramatic eerie emotional epic euphoric exciting exhilarating fun funny gloomy hopeful intense joy
lonely love lovely mellow melancholy mysterious ominous passionate playful positive negative
powerful relaxing romantic scary sexy soothing spooky upbeat uplifting whimsical wistful carefree
haunting inspiring motivational sombre somber solemn tranquil fearful fear annoying beautiful
boisterous rowdy rollicking rousing wry witty campy silly visceral volatile poignant amiable
good-natured humorous agressive cathartic bleak gentle sweet-sounding sensuous heartfelt
heartbreaking hypnotic menacing sinister tragic yearning reflective introspective celebratory
festive triumphal majestic grand serious sentimental soulful frantic restless chaotic hostile
pleasant comfortable lighthearted light-hearted optimistic pessimistic laid-back thrilling
arousing awakening bizarre weird calming loving touching soft groovy party relaxation
meditation dreamy suspense suspenseful tense sorrow grief despair rage fury joyous ecstatic
serenity calmness peace peaceful energy energizing pump-up indignant defiant triumphant
""".split()
EMOTION_VOCAB = {t.lower() for t in GEMS_TERMS}
EMOTION_VOCAB.update(t.lower() for t in GEOS_TERMS)
EMOTION_VOCAB.update(t.lower() for t in MOOD_TERMS)
# mots trop sensoriels / ambigus côté odeur qu'on ne veut PAS compter comme émotions
EMOTION_VOCAB -= {"strong", "active", "content", "clean", "power", "light", "soft"}
EMO_MULTI = sorted([t for t in EMOTION_VOCAB if " " in t], key=len, reverse=True)

STOPWORDS = set("""
a an the and or of in on at to for with by from as is are was were be been being it its this that
these those there here has have had do does did not no but so if then than into over under up down
out about very can could would should will may might just also some any each other more most such
only own same too s t i you he she they we me him her them my your his their our song track music
features featuring sounds sound like hear heard heard heard one two three
""".split())

_TOKEN_RE = re.compile(r"[a-z][a-z'\-]*")


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def extract_emotions(texts) -> list[str]:
    """Mots d'émotion trouvés dans une liste de textes (tags, légende) via EMOTION_VOCAB."""
    found: list[str] = []
    for t in texts:
        if not t:
            continue
        low = " " + " ".join(tokens(t)) + " "
        for m in EMO_MULTI:
            if f" {m} " in low and m not in found:
                found.append(m)
        for w in low.split():
            w2 = w.strip("'-")
            if w2 in EMOTION_VOCAB and w2 not in found:
                found.append(w2)
    return found


# ---------------------------------------------------------------------------
# NRC VAD v2.1
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def nrc() -> tuple[dict, list]:
    df = pd.read_csv(NRC_DIR / "NRC-VAD-Lexicon-v2.1.txt", sep="\t", keep_default_na=False,
                     na_values=[], quoting=3)
    df = df[~((df.valence == 0) & (df.arousal == 0) & (df.dominance == 0))]  # mots-outils
    lex = {str(t).lower(): (float(v), float(a)) for t, v, a in zip(df.term, df.valence, df.arousal)}
    mwe = sorted([t for t in lex if " " in t and len(t.split()) <= 3], key=len, reverse=True)
    return lex, mwe


def lexicon_va(text: str) -> tuple[float, float, int]:
    """Moyenne NRC VAD (ramenée dans [0,1]) des termes du texte ; renvoie (v, a, n_termes)."""
    lex, mwe = nrc()
    toks = [w.strip("'-") for w in tokens(text)]
    toks = [w for w in toks if w]
    seen = set()
    vals = []
    i = 0
    while i < len(toks):
        hit = None
        for n in (3, 2):
            if i + n <= len(toks):
                cand = " ".join(toks[i:i + n])
                if cand in lex:
                    hit = (cand, n)
                    break
        if hit is None:
            cand, n = toks[i], 1
            if cand in STOPWORDS or cand not in lex:
                i += 1
                continue
            hit = (cand, 1)
        term, n = hit
        if term not in seen:
            seen.add(term)
            vals.append(lex[term])
        i += n
    if not vals:
        return math.nan, math.nan, 0
    v = float(np.mean([x[0] for x in vals]))
    a = float(np.mean([x[1] for x in vals]))
    return (v + 1) / 2, (a + 1) / 2, len(vals)


# ---------------------------------------------------------------------------
# Fiches
# ---------------------------------------------------------------------------
def short_caption(caption: str, max_words: int = 40) -> str:
    """Légende telle quelle si < max_words mots, sinon premières phrases jusqu'à max_words."""
    caption = re.sub(r"\s+", " ", str(caption or "")).strip()
    if not caption:
        return ""
    words = caption.split()
    if len(words) < max_words:
        return caption.rstrip(".")
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", caption):
        if len(" ".join(out + [sent]).split()) > max_words:
            break
        out.append(sent)
    if not out:
        out = [" ".join(words[:max_words])]
    return " ".join(out).rstrip(".")


def clean_tag(t) -> str:
    t = str(t).strip().lower().replace("_", " ")
    t = re.sub(r"\s+", " ", t)
    return t


def dedup(seq) -> list[str]:
    out, seen = [], set()
    for x in seq:
        x = clean_tag(x)
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def build_fiche(sensory_words, caption_short, emotion_words, valence, arousal,
                max_tags: int = 15) -> str:
    sens = [w for w in dedup(sensory_words) if w not in set(emotion_words)][:max_tags]
    sens_txt = ", ".join(sens)
    if caption_short:
        sens_txt = (sens_txt + "; " if sens_txt else "") + caption_short
    parts = []
    if sens_txt:
        parts.append(f"sensory: {sens_txt}")
    emo = dedup(emotion_words)[:10]
    if emo:
        parts.append(f"emotion: {', '.join(emo)}")
    if valence is not None and not (isinstance(valence, float) and math.isnan(valence)) \
            and arousal is not None and not math.isnan(arousal):
        parts.append(f"valence {valence:.2f}, arousal {arousal:.2f}")
    return ". ".join(parts)


def finalize_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Complète emotion_words (lexique), V/A (lexique si non annotées) et la fiche."""
    fiches, vals, aros, srcs, emos = [], [], [], [], []
    for r in df.itertuples(index=False):
        tags = list(r.tags) if r.tags is not None else []
        emo = list(r.emotion_words) if r.emotion_words is not None else []
        cap_short = short_caption(r.caption) if r.caption else ""
        if not emo:
            emo = extract_emotions(tags + [cap_short])
        sens = [t for t in tags if clean_tag(t) not in set(emo)]
        v, a, src = r.valence, r.arousal, r.va_source
        if src != "annot" or v is None or (isinstance(v, float) and math.isnan(v)):
            text = ", ".join(dedup(sens)[:15]) + " " + cap_short + " " + ", ".join(emo)
            v, a, n = lexicon_va(text)
            src = "lexique" if n else "none"
        fiches.append(build_fiche(sens, cap_short, emo, v, a))
        vals.append(v)
        aros.append(a)
        srcs.append(src)
        emos.append(dedup(emo))
    df = df.copy()
    df["emotion_words"] = emos
    df["valence"] = np.array(vals, dtype=float)
    df["arousal"] = np.array(aros, dtype=float)
    df["va_source"] = srcs
    df["fiche"] = fiches
    return df


# ---------------------------------------------------------------------------
# Durées audio (avec cache)
# ---------------------------------------------------------------------------
def _ffmpeg_duration(path: str) -> float:
    try:
        p = subprocess.run([str(FFMPEG), "-hide_banner", "-i", path], capture_output=True,
                           text=True, timeout=60)
        m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", p.stderr)
        if m:
            h, mi, s = m.groups()
            return int(h) * 3600 + int(mi) * 60 + float(s)
    except Exception:
        pass
    return math.nan


def audio_duration(path: str) -> float:
    import mutagen
    try:
        f = mutagen.File(path)
        if f is not None and f.info is not None and f.info.length:
            return float(f.info.length)
    except Exception:
        pass
    return _ffmpeg_duration(path)


def bytes_duration(b: bytes) -> float:
    import mutagen
    try:
        f = mutagen.File(io.BytesIO(b))
        if f is not None and f.info is not None and f.info.length:
            return float(f.info.length)
    except Exception:
        pass
    try:  # repli : décodage complet par ffmpeg depuis stdin (durée = dernier time= affiché)
        p = subprocess.run([str(FFMPEG), "-hide_banner", "-nostats", "-i", "pipe:0", "-f", "null", "-",
                            "-progress", "pipe:2"], input=b, capture_output=True, timeout=120)
        t = re.findall(rb"out_time_ms=(\d+)", p.stderr)
        if t:
            return int(t[-1]) / 1e6
    except Exception:
        pass
    return math.nan


def _dur_worker(paths):
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((p, st.st_size, st.st_mtime, audio_duration(p)))
        except OSError:
            out.append((p, -1, -1.0, math.nan))
    return out


def durations(paths, n_jobs: int = 12) -> dict:
    """Durées (s) des fichiers, mises en cache dans derived/cache/durations.parquet."""
    from concurrent.futures import ProcessPoolExecutor

    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / "durations.parquet"
    cache = {}
    if cf.exists():
        c = pd.read_parquet(cf)
        cache = {p: (s, m, d) for p, s, m, d in zip(c.path, c["size"], c.mtime, c.duration)}
    todo = []
    res = {}
    for p in set(paths):
        try:
            st = os.stat(p)
        except OSError:
            res[p] = math.nan
            continue
        c = cache.get(p)
        if c is not None and c[0] == st.st_size and c[1] == st.st_mtime:
            res[p] = c[2]
        else:
            todo.append(p)
    if todo:
        chunks = [todo[i:i + 200] for i in range(0, len(todo), 200)]
        with ProcessPoolExecutor(n_jobs) as ex:
            for out in ex.map(_dur_worker, chunks):
                for p, s, m, d in out:
                    res[p] = d
                    cache[p] = (s, m, d)
        c = pd.DataFrame([(p, s, m, d) for p, (s, m, d) in cache.items()],
                         columns=["path", "size", "mtime", "duration"])
        c.to_parquet(cf, index=False)
    return res


def jdump(x) -> str:
    return json.dumps(x, ensure_ascii=False)
