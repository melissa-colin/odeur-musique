"""Index JamendoMaxCaps (incrémental, relançable).

- cache/jmc_index.parquet : (parquet, row, track_id) pour chaque parquet COMPLET présent dans
  musique/jamendomaxcaps/data (hf_hub_download n'y déplace un fichier qu'une fois terminé).
- cache/jmc_meta.parquet : métadonnées utiles des JSONL datés (id, nom, durée, licence, tags).
- cache/jmc_captions.parquet : légendes Qwen2-Audio (final_caption30sec.jsonl) si le fichier est arrivé.
Seuls les nouveaux parquet / un changement du nombre de JSONL déclenchent un recalcul.
"""
from __future__ import annotations

import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from common import CACHE, MUS

J = MUS / "jamendomaxcaps"


def _index_one(f: str):
    try:
        t = pq.ParquetFile(f).read(columns=["audio.path"])  # ~1 Ko lu par fichier
        paths = [x["path"] if isinstance(x, dict) else x for x in t.column(0).to_pylist()]
    except Exception as e:  # parquet illisible (ne devrait pas arriver)
        return f, None, repr(e)
    return f, paths, None


def build_index(n_jobs: int = 8) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "jmc_index.parquet"
    old = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["parquet", "row", "track_id"])
    done = set(old.parquet.unique())
    files = sorted(glob.glob(str(J / "data" / "train-*.parquet")))
    todo = [f for f in files if f not in done]
    print(f"[jmc] {len(files)} parquet présents, {len(todo)} à indexer", flush=True)
    rows, errors = [], []
    if todo:
        with ProcessPoolExecutor(n_jobs) as ex:
            for f, paths, err in ex.map(_index_one, todo, chunksize=4):
                if err:
                    errors.append((f, err))
                    continue
                for i, p in enumerate(paths):
                    rows.append((f, i, Path(p).stem))
        new = pd.DataFrame(rows, columns=["parquet", "row", "track_id"])
        old = pd.concat([old, new], ignore_index=True)
        old.to_parquet(out, index=False)
    for f, e in errors:
        print("[jmc] ERREUR", f, e)
    return old


def _meta_one(f: str):
    keep = []
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            mi = r.get("musicinfo") or {}
            tg = mi.get("tags") or {}
            keep.append({
                "track_id": str(r.get("id")),
                "name": r.get("name"),
                "duration": r.get("duration"),
                "license_ccurl": r.get("license_ccurl"),
                "vocalinstrumental": mi.get("vocalinstrumental") or "",
                "speed": mi.get("speed") or "",
                "acousticelectric": mi.get("acousticelectric") or "",
                "genres": list(tg.get("genres") or []),
                "instruments": list(tg.get("instruments") or []),
                "vartags": list(tg.get("vartags") or []),
            })
    return keep


def build_meta(n_jobs: int = 12) -> pd.DataFrame:
    out = CACHE / "jmc_meta.parquet"
    files = sorted(glob.glob(str(J / "[0-9]*.jsonl")))
    stamp = CACHE / "jmc_meta.stamp"
    sig = f"{len(files)}:{sum(os.path.getsize(f) for f in files)}"
    if out.exists() and stamp.exists() and stamp.read_text() == sig:
        return pd.read_parquet(out)
    print(f"[jmc] lecture de {len(files)} JSONL de métadonnées", flush=True)
    rows = []
    with ProcessPoolExecutor(n_jobs) as ex:
        for keep in ex.map(_meta_one, files, chunksize=8):
            rows.extend(keep)
    df = pd.DataFrame(rows).drop_duplicates("track_id", keep="last")
    df.to_parquet(out, index=False)
    stamp.write_text(sig)
    return df


def build_captions() -> pd.DataFrame | None:
    src = J / "final_caption30sec.jsonl"
    out = CACHE / "jmc_captions.parquet"
    if not src.exists():
        print("[jmc] final_caption30sec.jsonl absent (pas encore téléchargé)")
        return None
    st = os.stat(src)
    stamp = CACHE / "jmc_captions.stamp"
    sig = f"{st.st_size}:{st.st_mtime}"
    if out.exists() and stamp.exists() and stamp.read_text() == sig:
        return pd.read_parquet(out)
    rows = []
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append((str(r.get("id")), r.get("start_time"), r.get("end_time"), r.get("caption")))
    df = pd.DataFrame(rows, columns=["track_id", "start_time", "end_time", "caption"])
    df.to_parquet(out, index=False)
    stamp.write_text(sig)
    return df


if __name__ == "__main__":
    idx = build_index()
    meta = build_meta()
    caps = build_captions()
    print(f"[jmc] index {len(idx)} pistes ; méta {len(meta)} ; légendes {0 if caps is None else len(caps)}")
