"""Lecture des sources préparées (data/derived) -> « membres » (une ligne par élément d'une source).

Un membre = dict :
  mid       ID `<PREFIXE>-<id>` (devient l'ID de l'élément s'il est le membre canonique)
  src       préfixe de source (MTT, DEAM, PARFUM…) ; codes  liste des codes de droits
  cote      musique | odeur | eval
  audio     origine de l'audio : chemin, `<parquet>::<ligne>` ou "" ; mode lien | opus | parquet
  ext       extension du fichier dans unifie/ (d'origine en minuscules, .opus pour les .wav)
  duree, texte (fiche d'entrée SANS V/A ni familles), va (dict ou None), legendes (JMC),
  familles, smiles, cibles (éval), cles (recoupements connus : jamendo:<id>, allmusic:<id>…)

JamendoMaxCaps est reconstruit ici (et non lu dans music.parquet, qui n'indexe que 2 022 des 2 272
parquet et n'a pas les légendes) : mêmes règles de fiche que code/prep (finalize_rows), légende
résumée = première légende de 30 s, toutes les légendes horodatées dans legendes/.
"""
from __future__ import annotations

import glob
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from commun import (CACHE, DATA, DERIVED, N_JOBS, PREFIXE_EVAL, PREFIXE_MUSIQUE, CODE_SOURCE_ODEUR,
                    compose_fiche, dans_unifie, decoupe_fiche, est_nan, ids_uniques, retire_va)

JMC = DATA / "musique/jamendomaxcaps"


def _mode_ext(path: str, ext: str) -> tuple[str, str]:
    if ext == ".wav":
        return "opus", ".opus"
    return "lien", ext


def _present(path: str) -> bool:
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


def _va_musique(r) -> dict | None:
    if est_nan(r.valence) or est_nan(r.arousal):
        return None
    pref = PREFIXE_MUSIQUE[r.source]
    if r.va_source == "annot":
        return {"valence": round(float(r.valence), 4), "arousal": round(float(r.arousal), 4),
                "origine": "humaine", "source": pref}
    return {"valence": round(float(r.valence), 4), "arousal": round(float(r.arousal), 4),
            "origine": "lexique", "source": "NRC-VAD v2.1 (moyenne des termes de la fiche)"}


# ---------------------------------------------------------------------------
# Musique (sauf JamendoMaxCaps)
# ---------------------------------------------------------------------------
def membres_musique() -> list[dict]:
    m = pd.read_parquet(DERIVED / "music.parquet")
    m = m[m.source != "jamendomaxcaps"]
    out = []
    for src, g in m.groupby("source", sort=False):
        pref = PREFIXE_MUSIQUE[src]
        locaux = [i.split(":", 1)[1] for i in g.id]
        if src in ("emid", "wikimute"):  # le nom de fichier sert d'id : on retire l'extension
            sans = [os.path.splitext(x)[0] for x in locaux]
            dbl = pd.Series(sans).duplicated(keep=False).values
            locaux = [x if d else s for x, s, d in zip(locaux, sans, dbl)]
        if src == "mtg_jamendo":  # track_0000948 -> 948 (= identifiant de piste Jamendo)
            locaux = [str(int(x.replace("track_", ""))) for x in locaux]
        locaux = ids_uniques(locaux)
        from common import short_caption  # code/prep (lecture seule)
        for loc, r in zip(locaux, g.itertuples(index=False)):
            ap = r.audio_path or ""
            mid = f"{pref}-{loc}"
            if "::" in ap:  # audio dans un parquet (EMID)
                present = bool(r.audio_present)
                ext, mode = ".mp3", "parquet"
            else:
                present = _present(ap)
                mode, ext = _mode_ext(ap, Path(ap).suffix.lower())
            # origine supprimée (NETTOYAGE) mais fichier déjà dans unifie/ : unifie/ fait foi
            if not present and ap and dans_unifie("musique", mid + ext):
                present = True
            texte = retire_va(r.fiche)
            if src == "song_describer" and r.all_captions:  # légendes humaines supplémentaires
                caps = json.loads(r.all_captions)
                extra = [short_caption(c) for c in caps[1:] if c]
                if extra:
                    sens, emo = decoupe_fiche(texte)
                    texte = compose_fiche([sens] + extra, emo)
            cles = []
            if src in ("song_describer", "mtg_jamendo"):
                cles.append(f"jamendo:{int(loc)}")
            elif src == "4q":
                cles.append(f"allmusic:{loc}")
            elif src == "merge" and r.allmusic_id:
                cles.append(f"allmusic:{r.allmusic_id}")
            elif src == "deam":
                cles.append(f"deam:{loc}")
            elif src == "merp" and loc.startswith("deam_"):
                cles.append(f"deam:{loc[5:]}")
            out.append(dict(
                mid=mid, src=pref, codes=[pref], cote="musique",
                audio=ap if present else "", mode=mode if present else "", ext=ext if present else "",
                duree=None if est_nan(r.duration_s) else float(r.duration_s),
                texte=texte, va=_va_musique(r), legendes=None, familles=None, smiles=None,
                cibles=None, cles=cles))
    return out


# ---------------------------------------------------------------------------
# JamendoMaxCaps
# ---------------------------------------------------------------------------
def _chemins_parquet(f: str):
    try:
        t = pq.ParquetFile(f).read(columns=["audio.path"])
        col = t.column(0).to_pylist()
        return f, [Path(x["path"] if isinstance(x, dict) else x).stem for x in col], None
    except Exception as e:  # parquet incomplet / illisible
        return f, None, repr(e)


def index_jmc() -> pd.DataFrame:
    """(parquet, ligne, track_id) pour chaque parquet présent ; incrémental (cache unifie/.cache)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "jmc_index.parquet"
    old = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["parquet", "row", "track_id"])
    files = sorted(glob.glob(str(JMC / "data" / "train-*.parquet")))
    todo = [f for f in files if f not in set(old.parquet)]
    if todo:
        print(f"[jmc] indexation de {len(todo)} parquet", flush=True)
        rows = []
        with ProcessPoolExecutor(N_JOBS) as ex:
            for f, tids, err in ex.map(_chemins_parquet, todo, chunksize=4):
                if err:
                    print("[jmc] ERREUR", f, err)
                    continue
                rows += [(f, i, t) for i, t in enumerate(tids)]
        old = pd.concat([old, pd.DataFrame(rows, columns=["parquet", "row", "track_id"])], ignore_index=True)
        old.to_parquet(out, index=False)
    # Les parquet bruts sont supprimés après extraction (unifie/NETTOYAGE.md) : le cache fait alors foi,
    # sinon JamendoMaxCaps disparaîtrait de l'index à la reconstruction suivante (y compris si seule une
    # partie des parquet a été supprimée). Toutes les lignes du cache sont gardées : build.py décide de la
    # présence de l'audio (parquet encore là, ou mp3 déjà extrait dans unifie/ d'après le manifeste).
    return old


def legendes_jmc() -> dict[str, list[dict]]:
    src = JMC / "final_caption30sec.jsonl"
    out = CACHE / "jmc_legendes.parquet"
    stamp = CACHE / "jmc_legendes.stamp"
    if not src.exists():  # fichier brut supprimé : le cache fait foi (sinon toutes les légendes JMC disparaissent)
        if not out.exists():
            return {}
        print("[jmc] final_caption30sec.jsonl absent : légendes lues dans le cache", flush=True)
        sig = None
    else:
        st = os.stat(src)
        sig = f"{st.st_size}:{int(st.st_mtime)}"
    if out.exists() and (sig is None or (stamp.exists() and stamp.read_text() == sig)):
        df = pd.read_parquet(out)
    else:
        print("[jmc] lecture des légendes", flush=True)
        rows = []
        with open(src, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows.append((str(r.get("id")), r.get("start_time"), r.get("end_time"), r.get("caption") or ""))
        df = pd.DataFrame(rows, columns=["track_id", "debut", "fin", "texte"])
        df = df[df.texte.str.strip() != ""].drop_duplicates()
        df.to_parquet(out, index=False)
        stamp.write_text(sig)
    df = df.sort_values(["track_id", "debut"])
    res = {}
    for tid, d, f, t in zip(df.track_id, df.debut, df.fin, df.texte):
        res.setdefault(tid, []).append({"debut": d, "fin": f, "texte": t})
    return res


def membres_jmc() -> list[dict]:
    from common import finalize_rows  # code/prep : même fiche + V/A lexique que le reste

    idx = index_jmc().drop_duplicates("track_id", keep="first")  # pistes stockées deux fois
    leg = legendes_jmc()
    stamp = CACHE / "jmc_legendes.stamp"
    sig = f"{len(idx)}:{idx.parquet.nunique()}:" + (stamp.read_text() if stamp.exists() else "")
    fc = CACHE / "jmc_fiches.parquet"
    fs = CACHE / "jmc_fiches.stamp"
    if fc.exists() and fs.exists() and fs.read_text() == sig:
        df = pd.read_parquet(fc)
    else:
        meta = pd.read_parquet(DERIVED / "cache/jmc_meta.parquet").set_index("track_id")
        rows = []
        for r in idx.itertuples(index=False):
            tid = str(r.track_id)
            tags, dur = [], math.nan
            if tid in meta.index:
                mm = meta.loc[tid]
                tags = list(mm.genres) + list(mm.instruments) + list(mm.vartags)
                for t in (mm.vocalinstrumental, f"{mm.speed} tempo" if mm.speed else "", mm.acousticelectric):
                    if t:
                        tags.append(t)
                dur = float(mm.duration) if mm.duration else math.nan
            cl = leg.get(tid, [])
            rows.append(dict(track_id=tid, parquet=r.parquet, row=int(r.row), duree=dur,
                             caption=cl[0]["texte"] if cl else "", tags=tags, emotion_words=[],
                             valence=math.nan, arousal=math.nan, va_source="none"))
        print(f"[jmc] fiches de {len(rows)} pistes", flush=True)
        df = finalize_rows(pd.DataFrame(rows))
        df = df.drop(columns=["tags", "emotion_words"])
        df.to_parquet(fc, index=False)
        fs.write_text(sig)
    parquets = set(glob.glob(str(JMC / "data" / "train-*.parquet")))
    out = []
    for r in df.itertuples(index=False):
        # audio : parquet encore là, ou mp3 déjà extrait dans unifie/ (unifie/ fait foi)
        a = r.parquet in parquets or dans_unifie("musique", f"JMC-{r.track_id}.mp3")
        va = None
        if r.va_source == "lexique" and not est_nan(r.valence):
            va = {"valence": round(float(r.valence), 4), "arousal": round(float(r.arousal), 4),
                  "origine": "lexique", "source": "NRC-VAD v2.1 (moyenne des termes de la fiche)"}
        out.append(dict(
            mid=f"JMC-{r.track_id}", src="JMC", codes=["JMC"], cote="musique",
            audio=f"{r.parquet}::{r.row}" if a else "", mode="parquet" if a else "", ext=".mp3" if a else "",
            duree=None if est_nan(r.duree) else float(r.duree), texte=retire_va(r.fiche), va=va,
            legendes=leg.get(r.track_id) or None, familles=None, smiles=None, cibles=None,
            cles=[f"jamendo:{int(r.track_id)}"]))
    return out


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
_META_EVAL = ["dataset", "subset", "stimulus", "title", "paper", "prompt", "split", "overlap", "n_raters"]


def _valeur(v):
    if isinstance(v, str):
        s = v.strip()
        if s[:1] in "[{":
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return v
        return v
    if hasattr(v, "item"):
        return v.item()
    return v


def membres_eval() -> list[dict]:
    e = pd.read_parquet(DERIVED / "eval.parquet")
    out = []
    for ds, g in e.groupby("dataset", sort=False):
        pref = PREFIXE_EVAL[ds]
        locaux = ids_uniques([i.split(":", 1)[1] for i in g.id])
        for loc, (_, r) in zip(locaux, g.iterrows()):
            ap = r.audio_path if isinstance(r.audio_path, str) else ""
            present = bool(r.audio_present) and _present(ap)
            if not present and ap:  # origine supprimée mais fichier déjà dans unifie/ : unifie/ fait foi
                present = dans_unifie("eval", f"{pref}-{loc}" + _mode_ext(ap, Path(ap).suffix.lower())[1])
            mode, ext = _mode_ext(ap, Path(ap).suffix.lower()) if present else ("", "")
            cib = {}
            for c in _META_EVAL + [c for c in e.columns if c.startswith("target_")]:
                v = r[c]
                if v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip()):
                    continue
                cib[{"split": "split_origine", "overlap": "remarque"}.get(c, c)] = _valeur(v)
            cles = []
            if ds == "crosscultural_taste":
                cles.append(f"tasty:{loc}")
            elif ds == "sonic_seasoning" and loc.startswith("tasty-musicgen_"):
                cles.append("tasty:" + loc[len("tasty-musicgen_"):])
            elif ds == "taste_affect":
                cles.append(f"guedes:{loc}")
            elif ds == "sonic_seasoning" and "Guedes2023_Taste_Affect_" in loc:
                cles.append("guedes:" + loc.rsplit("_", 1)[1])
            out.append(dict(
                mid=f"{pref}-{loc}", src=pref, codes=[pref], cote="eval",
                audio=ap if present else "", mode=mode, ext=ext,
                duree=None if est_nan(r.duration_s) else float(r.duration_s), texte="", va=None,
                legendes=None, familles=None, smiles=None, cibles=cib, cles=cles))
    return out


# ---------------------------------------------------------------------------
# Odeurs
# ---------------------------------------------------------------------------
_COURT = {"doevent_perfume": "doevent", "kaggle_luckyscent": "luckyscent", "scento": "scento",
          "perfume_occasion": "occasion", "perfume_dataset": "perfume_dataset",
          "moss2016": "moss", "dejou2026": "dejou"}


def _liste(x) -> list:
    if x is None:
        return []
    if isinstance(x, str):
        x = x.strip()
        if not x:
            return []
        try:
            return list(json.loads(x))
        except json.JSONDecodeError:
            return [x]
    try:
        return [v for v in list(x) if v is not None and str(v) != ""]
    except TypeError:
        return []


def _s(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x).strip()


def membres_odeurs() -> list[dict]:
    o = pd.read_parquet(DERIVED / "odeurs.parquet")
    locaux, prefs = [], []
    for i, t in zip(o.id, o.type):
        src, loc = i.split(":", 1)
        if t == "parfum":
            loc = loc if src == "parfumo" else f"{_COURT.get(src, src)}_{loc}"
        elif t == "molecule":
            loc = loc.replace("-", "neg") if loc.startswith("-") else loc
        elif t == "odeur_nommee":
            loc = f"{_COURT.get(src, src)}_{loc}"
        locaux.append(loc)
        prefs.append(f"{t}")
    # unicité par préfixe
    df_ids = pd.DataFrame({"t": prefs, "loc": locaux})
    fin = [None] * len(o)
    for t, g in df_ids.groupby("t"):
        for k, u in zip(g.index, ids_uniques(g["loc"].tolist())):
            fin[k] = u
    out = []
    for loc, r in zip(fin, o.itertuples(index=False)):
        pref = {"parfum": "PARFUM", "molecule": "MOL", "matiere": "MATIERE", "odeur_nommee": "ODEUR"}[r.type]
        srcs = [str(s) for s in _liste(r.sources)]
        if r.type == "matiere":
            srcs = ["scento"]
        vh = r.valence_human_by_source
        if isinstance(vh, str) and vh.strip().startswith("{"):
            srcs += [s for s in json.loads(vh) if s not in srcs]
        codes = []
        for s in srcs:
            c = CODE_SOURCE_ODEUR.get(s, s.upper())
            if c not in codes:
                codes.append(c)
        texte = "" if bool(r.fiche_vide) else _s(r.fiche_entree)
        va = None
        if not est_nan(r.valence_human):
            va = {"valence": round(float(r.valence_human), 4),
                  "arousal": None if est_nan(r.arousal) else round(float(r.arousal), 4),
                  "origine": "humaine",
                  "origine_arousal": "absente" if est_nan(r.arousal) else "lexique",
                  "source": _s(r.valence_human_source)}
        elif r.va_source == "lexique" and not est_nan(r.valence) and not est_nan(r.arousal):
            va = {"valence": round(float(r.valence), 4), "arousal": round(float(r.arousal), 4),
                  "origine": "lexique", "source": "NRC-VAD v2.1 (moyenne des descripteurs)"}
        fam = {}
        acc = [str(a) for a in _liste(r.accords22)]
        if acc:
            fam["parfumo"] = acc
        if _s(r.famille_doevent):
            d = {"famille": _s(r.famille_doevent), "sous_famille": _s(r.sousfamille_doevent)}
            if _s(r.fragrances_doevent):
                d["libelle_roue"] = _s(r.fragrances_doevent)
            fam["doevent"] = d
        fs = [str(x) for x in _liste(r.famille_scento)]
        if fs:
            fam["scento"] = {"famille": fs[0], **({"famille_secondaire": fs[1]} if len(fs) > 1 else {})}
        if _s(r.famille_matiere_scento):
            fam["scento"] = {"famille": _s(r.famille_matiere_scento)}
        out.append(dict(
            mid=f"{pref}-{loc}", src=pref, codes=codes, cote="odeur", audio="", mode="", ext="",
            duree=None, texte=texte, va=va, legendes=None, familles=fam or None,
            smiles=_s(r.smiles) or None, cibles=None, cles=[], nom=_s(r.name)))
    return out
