"""Chargement des vecteurs gelés et des cibles, alignés par ID.

Les vecteurs (features/*.npy) restent tels quels. On construit une seule fois (cache .npz) des tables d'indices
qui disent quelle ligne de quel tableau va avec quelle cible :
  mus  : paires musique (ligne audio, ligne texte) + split + valence/arousal
  mol  : paires molécule (ligne Morgan, ligne texte) + split + valence/arousal
  parf : textes de parfums qui ont des familles Parfumo (21, multi-label) + split + V/A
Si les features ou index.csv changent, supprimer le cache.
"""
import os
import json
import numpy as np
import pandas as pd

RACINE = os.environ.get("ODEUR_RACINE", "/data1/mcolin006/odeur-musique")
U = f"{RACINE}/unifie"
F = f"{RACINE}/features"
CACHE = f"{RACINE}/resultats/modele/cache/donnees.npz"
ACCORDS = json.load(open(f"{RACINE}/data/derived/parfumo_accords.json"))  # les 21 familles Parfumo
SPLITS = ["train", "val", "test"]


def lire_vecteurs(nom):
    """features/<nom>.npy (lu à la demande) + la liste des IDs."""
    return np.load(f"{F}/{nom}.npy", mmap_mode="r"), open(f"{F}/{nom}_ids.txt").read().split()


def lire_va(i):
    """(v, a, v humaine ?, a humaine ?) ; NaN s'il n'y a pas de V/A."""
    try:
        d = json.load(open(f"{U}/valence_arousal/{i}.json"))
    except FileNotFoundError:
        return np.nan, np.nan, False, False
    h = d["origine"] == "humaine"
    return d["valence"], d["arousal"], h, h and d.get("origine_arousal", "humaine") == "humaine"


def retirer_doublons(rangs, split, seuil=0.99):
    """JamendoMaxCaps contient des morceaux mis en ligne deux fois sous deux IDs. Une musique de val/test dont
    l'audio CLAP a un cosinus > seuil avec une musique du train est retirée (split = -1)."""
    import torch
    from modele import choisir_gpu
    dev = choisir_gpu()
    A = np.array(lire_vecteurs("audio_clap")[0])
    norm = lambda r: torch.nn.functional.normalize(torch.as_tensor(A[r], device=dev).float(), dim=-1).half()
    tr = norm(rangs[split == 0])
    split = split.copy()
    for s in [1, 2]:
        k = np.where(split == s)[0]
        for b in range(0, len(k), 2048):
            mx = (norm(rangs[k[b:b + 2048]]) @ tr.T).max(1).values.float().cpu().numpy()
            split[k[b:b + 2048][mx > seuil]] = -1
        print(f"  doublons retirés du {SPLITS[s]} : {(split[k] == -1).sum()} / {len(k)}")
    return split


def construire_cache():
    print("construction du cache (index.csv et JSON)...")
    idx = pd.read_csv(f"{U}/index.csv", keep_default_na=False)
    split = dict(zip(idx.id, idx.split.map(SPLITS.index)))
    a_ids = lire_vecteurs("audio_clap")[1]
    t_ids = lire_vecteurs("texte_bge")[1]
    m_ids = lire_vecteurs("molecule_morgan")[1]
    pos_t = {i: k for k, i in enumerate(t_ids)}
    pos_m = {i: k for k, i in enumerate(m_ids)}

    mus = [(k, pos_t[i], i) for k, i in enumerate(a_ids) if i in pos_t]
    mol = [(pos_m[i], pos_t[i], i) for i in m_ids if i in pos_t]
    avec_fam = set(idx.id[(idx.familles.astype(str) == "True") & idx.id.str.startswith("PARFUM-")])
    parf = []
    for i in t_ids:
        if i in avec_fam:
            acc = json.load(open(f"{U}/familles/{i}.json")).get("parfumo", [])
            if acc:
                parf.append((pos_t[i], i, [ACCORDS.index(a) for a in acc if a in ACCORDS]))

    D = {}
    for nom, lignes, col in [("mus", mus, "ia"), ("mol", mol, "im")]:
        D[f"{nom}_{col}"] = np.array([l[0] for l in lignes], dtype=np.int64)
        D[f"{nom}_it"] = np.array([l[1] for l in lignes], dtype=np.int64)
        D[f"{nom}_id"] = np.array([l[2] for l in lignes])
    D["parf_it"] = np.array([p[0] for p in parf], dtype=np.int64)
    D["parf_id"] = np.array([p[1] for p in parf])
    D["parf_fam"] = np.zeros((len(parf), len(ACCORDS)), dtype=np.float32)
    for k, p in enumerate(parf):
        D["parf_fam"][k, p[2]] = 1

    for nom in ["mus", "mol", "parf"]:
        ids = D[f"{nom}_id"]
        D[f"{nom}_split"] = np.array([split[i] for i in ids], dtype=np.int64)
        va = [lire_va(i) for i in ids]
        D[f"{nom}_va"] = np.array([(v[0], v[1]) for v in va], dtype=np.float32).reshape(-1, 2)
        D[f"{nom}_vah"] = np.array([(v[2], v[3]) for v in va], dtype=bool).reshape(-1, 2)
        print(f"  {nom} : {len(ids)} éléments, dont {D[f'{nom}_vah'][:, 0].sum()} à V/A humaine")
    D["mus_split"] = retirer_doublons(D["mus_ia"], D["mus_split"])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **D)
    return D


def charger():
    """D (tables d'indices et cibles) et X (vecteurs gelés : audio, texte, mol)."""
    D = dict(np.load(CACHE)) if os.path.exists(CACHE) else construire_cache()
    X = {"audio": lire_vecteurs("audio_clap")[0], "texte": lire_vecteurs("texte_bge")[0],
         "mol": lire_vecteurs("molecule_morgan")[0]}
    return D, X


def indices(D, nom, split, humaine=False):
    """Positions des lignes de la table `nom` dans un split (option : V/A humaine seulement)."""
    ok = D[f"{nom}_split"] == SPLITS.index(split)
    if humaine:
        ok &= D[f"{nom}_vah"][:, 0]
    return np.where(ok)[0]


def lire_texte(i, n=120):
    try:
        return open(f"{U}/texte/{i}.txt").read()[:n].replace("\n", " ")
    except FileNotFoundError:
        return ""


def lire_familles(i):
    try:
        return json.load(open(f"{U}/familles/{i}.json")).get("parfumo", [])
    except FileNotFoundError:
        return []
