"""Embeddings texte des fiches (odeurs : colonne fiche_entree, sans cibles) avec BAAI/bge-base-en-v1.5 (CPU, normalisés, float16).

Sorties : derived/emb_text_music.npy + emb_text_music_ids.txt, derived/emb_text_odeurs.npy +
emb_text_odeurs_ids.txt (même ordre que les lignes des .npy).
Les fiches identiques ne sont encodées qu'une fois ; un cache fiche -> vecteur
(derived/cache/emb_cache_*.npy) rend la commande relançable : seules les nouvelles fiches sont encodées.
Usage : python embed.py [odeurs] [music] [--skip-source jamendomaxcaps]
"""
from __future__ import annotations

import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd

from common import BASE, CACHE, DERIVED

MODEL = "BAAI/bge-base-en-v1.5"


def _key(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def encode_cached(texts: list[str], name: str, model) -> np.ndarray:
    kf, vf = CACHE / f"emb_cache_{name}_keys.txt", CACHE / f"emb_cache_{name}.npy"
    keys, vecs = [], np.zeros((0, 768), dtype=np.float16)
    if kf.exists() and vf.exists():
        keys = kf.read_text().split("\n") if kf.stat().st_size else []
        vecs = np.load(vf)
    pos = {k: i for i, k in enumerate(keys)}
    uniq = list(dict.fromkeys(texts))
    todo = [t for t in uniq if _key(t) not in pos]
    print(f"[embed:{name}] {len(texts)} fiches, {len(uniq)} distinctes, {len(todo)} à encoder", flush=True)
    if todo:
        t0 = time.time()
        bs = 20000  # sauvegarde intermédiaire du cache
        for i in range(0, len(todo), bs):
            chunk = todo[i:i + bs]
            e = model.encode(chunk, batch_size=128, normalize_embeddings=True, show_progress_bar=False,
                             convert_to_numpy=True).astype(np.float16)
            vecs = np.concatenate([vecs, e])
            for t in chunk:
                pos[_key(t)] = len(keys)
                keys.append(_key(t))
            np.save(vf, vecs)
            kf.write_text("\n".join(keys))
            el = time.time() - t0
            done = i + len(chunk)
            print(f"[embed:{name}] {done}/{len(todo)} en {el / 60:.1f} min "
                  f"({done / el:.0f} fiches/s, reste ~{(len(todo) - done) / (done / el) / 60:.0f} min)", flush=True)
    return vecs[[pos[_key(t)] for t in texts]]


def main(which, skip):
    import torch

    torch.set_num_threads(16)
    os.environ.setdefault("HF_HOME", str(BASE / "hf_cache"))
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, device="cpu")
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, fn in (("odeurs", "odeurs.parquet"), ("music", "music.parquet")):
        if name not in which:
            continue
        # odeurs : fiche_entree (sans familles ni V/A = sans cible) ; musique : fiche
        col = "fiche_entree" if name == "odeurs" else "fiche"
        df = pd.read_parquet(DERIVED / fn, columns=["id", "source", col]).rename(columns={col: "fiche"})
        if skip and name == "music":
            df = df[~df.source.isin(skip)]
        t0 = time.time()
        emb = encode_cached(df.fiche.fillna("").tolist(), name, model)
        np.save(DERIVED / f"emb_text_{name}.npy", emb)
        (DERIVED / f"emb_text_{name}_ids.txt").write_text("\n".join(df.id) + "\n")
        print(f"[embed:{name}] {emb.shape} écrit en {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    skip = []
    if "--skip-source" in args:
        i = args.index("--skip-source")
        skip = args[i + 1].split(",")
        args = args[:i] + args[i + 2:]
    main(args or ["odeurs", "music"], skip)
