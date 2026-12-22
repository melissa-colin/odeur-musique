"""Parfums les plus proches d'une musique (ou d'un texte libre) dans l'espace des mots.

Idée testée : « le texte fait le pont ». Chaque musique et chaque parfum sont décrits en mots ;
un encodeur de texte déjà entraîné (BAAI/bge-base-en-v1.5, sans aucun réentraînement) transforme
chaque description en vecteur normalisé ; les parfums voisins d'une musique sont ceux dont le
vecteur a la plus grande similarité cosinus avec celui de la musique.

- musique : texte d'entrée de unifie/texte/<ID>.txt (SANS valence/arousal ni familles), encodé ici ;
- parfums : `fiche_entree` de data/derived/odeurs.parquet (type == parfum, fiche non vide),
  vecteurs déjà calculés dans data/derived/emb_text_odeurs.npy (même modèle, même normalisation).

Usage (sur deepeirb) :
    python voisins.py MERGE-A025                  # 5 voisins d'une musique du dataset unifié
    python voisins.py MERGE-A025 -k 10 --sensory  # sans la partie « emotion: » du texte musique
    python voisins.py MERGE-A025 --centre         # vecteurs centrés (conseillé : évite les parfums « hubs »)
    python voisins.py --texte "sad slow piano ballad, rainy day"
    python voisins.py MERGE-A025 --json           # sortie JSON (pour un autre script)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/data1/mcolin006/odeur-musique")
UNIFIE = BASE / "unifie"
DERIVED = BASE / "data/derived"
SORTIE = BASE / "resultats/test_mots"
CACHE = SORTIE / "cache"
MODELE = "BAAI/bge-base-en-v1.5"

# Les 21 familles (« accords ») Parfumo, dans l'ordre de parfumo_accords.json
FAMILLES_PARFUMO = json.loads((DERIVED / "parfumo_accords.json").read_text()) if DERIVED.exists() else []


# ---------------------------------------------------------------------------
# Parfums
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def parfums() -> tuple[pd.DataFrame, np.ndarray]:
    """(table des parfums utilisables, matrice des vecteurs float32 alignée sur ses lignes).

    Utilisables = type parfum et fiche d'entrée non vide (sinon pas de texte, donc pas de voisin).
    """
    cols = ["id", "type", "name", "brand", "fiche_entree", "fiche_vide", "accords22", "famille_doevent",
            "sousfamille_doevent", "famille_scento", "valence", "arousal", "va_source"]
    o = pd.read_parquet(DERIVED / "odeurs.parquet", columns=cols)
    ids = (DERIVED / "emb_text_odeurs_ids.txt").read_text().split("\n")
    ids = [i for i in ids if i]
    emb = np.load(DERIVED / "emb_text_odeurs.npy", mmap_mode="r")
    assert len(ids) == len(o) == emb.shape[0] and list(o.id) == ids, "embeddings et odeurs.parquet désalignés"
    garde = (o.type == "parfum") & ~o.fiche_vide & (o.fiche_entree.fillna("").str.strip() != "")
    p = o[garde].reset_index(drop=True)
    e = np.asarray(emb[np.flatnonzero(garde.values)], dtype=np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)  # déjà normalisés ; on renormalise après float16
    p["accords22"] = p.accords22.apply(lambda a: [str(x) for x in a] if a is not None else [])
    p["famille_scento"] = p.famille_scento.apply(lambda a: [str(x) for x in a] if a is not None else [])
    return p, e


# ---------------------------------------------------------------------------
# Modèle de texte et textes musique
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def modele():
    import torch

    torch.set_num_threads(16)
    os.environ.setdefault("HF_HOME", str(BASE / "hf_cache"))
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODELE, device="cpu")


def encoder(textes: list[str], nom_cache: str | None = None) -> np.ndarray:
    """Vecteurs normalisés (float32) ; cache disque optionnel (resultats/test_mots/cache/<nom>.npz)."""
    cle = hashlib.sha1("\n\x00".join(textes).encode()).hexdigest()[:16]
    if nom_cache:
        f = CACHE / f"{nom_cache}_{cle}.npy"
        if f.exists():
            return np.load(f)
    v = modele().encode(textes, batch_size=64, normalize_embeddings=True, show_progress_bar=False,
                        convert_to_numpy=True).astype(np.float32)
    if nom_cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, v)
    return v


def texte_musique(id_: str) -> str:
    f = UNIFIE / "texte" / f"{id_}.txt"
    if not f.exists():
        raise FileNotFoundError(f"pas de texte d'entrée pour {id_} ({f})")
    return f.read_text(encoding="utf-8").strip()


def partie_sensory(texte: str) -> str:
    """Garde seulement la partie « sensory: … » (retire « . emotion: … » et tout ce qui suit)."""
    t = re.split(r"(?:^|\.\s*)emotion:", texte, maxsplit=1)[0].strip()
    return t.rstrip(". ").strip()


# ---------------------------------------------------------------------------
# Voisins et familles
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def parfums_centres() -> np.ndarray:
    _, e = parfums()
    ec = e - np.load(CACHE / "moyenne_parfums.npy")
    return ec / np.linalg.norm(ec, axis=1, keepdims=True)


def centrer_musique(vec: np.ndarray) -> np.ndarray:
    """Retire le vecteur moyen des textes musique (calculé par experiences.py sur les 6 052 musiques à V/A humaine)."""
    v = vec - np.load(CACHE / "moyenne_musique.npy")
    return v / np.linalg.norm(v)


def plus_proches(vec: np.ndarray, k: int = 5, centre: bool = False) -> tuple[np.ndarray, np.ndarray, int, float]:
    """(indices des k parfums les plus proches, similarités, indice du plus éloigné, sa similarité).

    centre=True : cosinus entre vecteurs dont on a retiré la moyenne de chaque côté (musique / parfums),
    ce qui limite les « hubs » (quelques parfums à fiche courte et générique, voisins de presque tout).
    """
    e = parfums_centres() if centre else parfums()[1]
    if centre:
        vec = centrer_musique(vec)
    s = e @ vec.astype(np.float32)
    top = np.argpartition(-s, k)[:k]
    top = top[np.argsort(-s[top])]
    loin = int(np.argmin(s))
    return top, s[top], loin, float(s[loin])


# Repli quand un parfum n'a pas d'accords Parfumo : sa famille doevent, traduite en famille Parfumo
# (les 7 familles doevent ont toutes un équivalent direct parmi les 21 familles Parfumo).
DOEVENT_VERS_PARFUMO = {
    "FLORAL": "Floral", "WOODY": "Woody", "AMBERY (ORIENTAL)": "Oriental", "AROMATIC FOUGERE": "Fougère",
    "CITRUS": "Citrus", "CHYPRE": "Chypre", "LEATHER": "Leathery",
}


def familles_parfumo(r, repli_doevent: bool = False) -> list[str]:
    acc = list(r.accords22)
    if not acc and repli_doevent and r.famille_doevent in DOEVENT_VERS_PARFUMO:
        acc = [DOEVENT_VERS_PARFUMO[r.famille_doevent]]
    return acc


def vote_parfumo(lignes: pd.DataFrame, poids=None, repli_doevent: bool = False) -> dict[str, float]:
    """Distribution des familles Parfumo : chaque parfum répartit 1 voix (× poids) sur ses accords.

    Les parfums sans accord Parfumo ne votent pas (sauf repli_doevent : leur famille doevent traduite).
    Renvoie des parts qui somment à 1 (ou {}).
    """
    tot = Counter()
    poids = np.ones(len(lignes)) if poids is None else np.asarray(poids, dtype=float)
    for (_, r), w in zip(lignes.iterrows(), poids):
        acc = familles_parfumo(r, repli_doevent)
        if len(acc):
            for a in acc:
                tot[a] += w / len(acc)
    z = sum(tot.values())
    return {a: v / z for a, v in tot.most_common()} if z else {}


def familles_texte(r) -> str:
    parts = []
    if len(r.accords22):
        parts.append("Parfumo: " + ", ".join(r.accords22))
    if r.famille_doevent:
        parts.append(f"doevent: {r.famille_doevent}" + (f" / {r.sousfamille_doevent}" if r.sousfamille_doevent else ""))
    if len(r.famille_scento):
        parts.append("Scento: " + ", ".join(r.famille_scento))
    return " | ".join(parts) or "(aucune famille)"


def extrait(t: str, n: int = 160) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


def chercher(texte: str, k: int = 5, ponderer: bool = True, centre: bool = False) -> dict:
    """Voisins d'un texte : dict prêt à afficher ou à sérialiser en JSON."""
    p, _ = parfums()
    vec = encoder([texte])[0]
    top, sims, loin, s_loin = plus_proches(vec, k, centre)
    if centre:
        sims = np.clip(sims, 1e-6, None)  # poids du vote : cosinus centrés (positifs pour les voisins)
    lignes = p.iloc[top]
    vote = vote_parfumo(lignes, sims if ponderer else None)
    vote_repli = vote_parfumo(lignes, sims if ponderer else None, repli_doevent=True)
    voisins = [
        {"rang": i + 1, "id": r.id, "nom": r["name"], "similarite": round(float(s), 4),
         "familles": familles_texte(r), "parfumo": list(r.accords22), "doevent": r.famille_doevent,
         "scento": list(r.famille_scento), "fiche": extrait(r.fiche_entree),
         "valence_lexique": None if pd.isna(r.valence) else round(float(r.valence), 3),
         "arousal_lexique": None if pd.isna(r.arousal) else round(float(r.arousal), 3)}
        for i, ((_, r), s) in enumerate(zip(lignes.iterrows(), sims))
    ]
    rl = p.iloc[loin]
    return {
        "texte": texte, "k": k, "centre": centre, "n_parfums_candidats": len(p),
        "voisins": voisins,
        "distribution_parfumo": {a: round(v, 4) for a, v in vote.items()},
        "n_voisins_avec_accords_parfumo": int(sum(len(a) > 0 for a in lignes.accords22)),
        "distribution_parfumo_repli_doevent": {a: round(v, 4) for a, v in vote_repli.items()},
        "n_voisins_votants_repli": int(sum(len(familles_parfumo(r, True)) > 0 for _, r in lignes.iterrows())),
        "plus_eloigne": {"id": rl.id, "nom": rl["name"], "similarite": round(s_loin, 4),
                         "familles": familles_texte(rl), "fiche": extrait(rl.fiche_entree)},
    }


def afficher(res: dict, titre: str) -> None:
    print(f"\n=== {titre}")
    print(f"texte : {extrait(res['texte'], 300)}")
    print(f"{res['k']} parfums les plus proches (parmi {res['n_parfums_candidats']} parfums avec texte"
          f"{', vecteurs centrés' if res['centre'] else ''}) :")
    for v in res["voisins"]:
        print(f"  {v['rang']}. {v['nom']}  [cos {v['similarite']:.3f}]")
        print(f"     familles : {v['familles']}")
        print(f"     fiche    : {v['fiche']}")
    d = res["distribution_parfumo"]
    print(f"Familles Parfumo des {res['k']} voisins (vote pondéré par la similarité, "
          f"{res['n_voisins_avec_accords_parfumo']} voisins ont des accords Parfumo) :")
    print("  " + (", ".join(f"{a} {100 * v:.0f} %" for a, v in d.items()) or "(aucune)"))
    d2 = res["distribution_parfumo_repli_doevent"]
    print(f"Même vote avec repli sur la famille doevent (traduite) pour les parfums sans accords Parfumo "
          f"({res['n_voisins_votants_repli']} votants) :")
    print("  " + (", ".join(f"{a} {100 * v:.0f} %" for a, v in d2.items()) or "(aucune)"))
    le = res["plus_eloigne"]
    print(f"Parfum le plus éloigné : {le['nom']} [cos {le['similarite']:.3f}] — {le['familles']}")
    print(f"     fiche : {le['fiche']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="ID(s) de musique du dataset unifié (ex. MERGE-A025)")
    ap.add_argument("--texte", help="texte libre (anglais) à la place d'un ID")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--sensory", action="store_true", help="ne garder que la partie « sensory: » du texte musique")
    ap.add_argument("--centre", action="store_true",
                    help="retirer la moyenne des vecteurs (musique et parfums) avant le cosinus : moins de « hubs »")
    ap.add_argument("--sans-poids", action="store_true", help="vote de familles non pondéré par la similarité")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    requetes = [(f"texte libre", a.texte)] if a.texte else []
    for i in a.ids:
        t = texte_musique(i)
        requetes.append((i, partie_sensory(t) if a.sensory else t))
    if not requetes:
        ap.error("donner un ID de musique ou --texte")
    out = []
    for titre, t in requetes:
        if not t:
            print(f"{titre} : texte vide (rien à chercher)", file=sys.stderr)
            continue
        r = chercher(t, a.k, ponderer=not a.sans_poids, centre=a.centre)
        r["requete"] = titre
        out.append(r)
        if not a.json:
            afficher(r, titre)
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
