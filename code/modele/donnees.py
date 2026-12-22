"""Chargement des vecteurs gelés et des cibles, alignés par ID.

Les vecteurs (features/*.npy) restent tels quels. On construit une seule fois (cache .npz) des tables
d'indices qui disent quelle ligne de quel tableau va avec quelle cible :
  mus  : paires musique (ligne audio, ligne texte) + split + valence/arousal
  mol  : paires molécule (ligne morgan, ligne texte) + split + valence/arousal
  parf : textes de parfums qui ont des accords Parfumo (21 familles, multi-label) + split + V/A
"""
import os
import json
import numpy as np
import pandas as pd

RACINE = os.environ.get("ODEUR_RACINE", "/data1/mcolin006/odeur-musique")
U = f"{RACINE}/unifie"
F = f"{RACINE}/features"
CACHE = f"{RACINE}/resultats/modele/cache"
ACCORDS = json.load(open(f"{RACINE}/data/derived/parfumo_accords.json"))  # 21 familles Parfumo
SPLITS = ["train", "val", "test"]


def lire_vecteurs(nom):
    """features/<nom>.npy (lu à la demande, mmap) + la liste des IDs, une par ligne."""
    X = np.load(f"{F}/{nom}.npy", mmap_mode="r")
    ids = open(f"{F}/{nom}_ids.txt").read().split()
    assert len(ids) == len(X), nom
    return X, ids


def lire_va(i):
    """(v, a, v_humaine, a_humaine) ; NaN si pas de fichier."""
    try:
        d = json.load(open(f"{U}/valence_arousal/{i}.json"))
    except FileNotFoundError:
        return np.nan, np.nan, False, False
    h = d["origine"] == "humaine"
    return d["valence"], d["arousal"], h, h and d.get("origine_arousal", "humaine") == "humaine"


def retirer_doublons(rangs, split, seuil=0.99):
    """Fuite train -> val/test : JamendoMaxCaps contient des morceaux mis en ligne deux fois sous deux IDs
    (même audio, même durée). Une musique de val/test dont l'audio CLAP a un cosinus > seuil avec une
    musique du train est retirée (split = -1)."""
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
        print(f"  doublons retirés du split {SPLITS[s]} : {(split[k] == -1).sum()} / {len(k)}")
    return split


def construire_cache():
    print("construction du cache (lecture de index.csv et des JSON)...")  # v2 : + retrait des doublons val/test
    idx = pd.read_csv(f"{U}/index.csv", keep_default_na=False)
    split = dict(zip(idx.id, idx.split.map(SPLITS.index)))
    a_ids = lire_vecteurs("audio_clap")[1]
    t_ids = lire_vecteurs("texte_bge")[1]
    m_ids = lire_vecteurs("molecule_morgan")[1] if os.path.exists(f"{F}/molecule_morgan.npy") else []
    pos_t = {i: k for k, i in enumerate(t_ids)}
    pos_m = {i: k for k, i in enumerate(m_ids)}

    # éléments utiles : ceux qui ont une paire, plus les parfums avec familles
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
    for nom, lignes, cols in [("mus", mus, ("ia", "it")), ("mol", mol, ("im", "it"))]:
        D[f"{nom}_{cols[0]}"] = np.array([l[0] for l in lignes], dtype=np.int64)
        D[f"{nom}_{cols[1]}"] = np.array([l[1] for l in lignes], dtype=np.int64)
        D[f"{nom}_id"] = np.array([l[2] for l in lignes])
    D["parf_it"] = np.array([p[0] for p in parf], dtype=np.int64)
    D["parf_id"] = np.array([p[1] for p in parf])
    fam = np.zeros((len(parf), len(ACCORDS)), dtype=np.float32)
    for k, p in enumerate(parf):
        fam[k, p[2]] = 1
    D["parf_fam"] = fam

    for nom in ["mus", "mol", "parf"]:
        ids = D[f"{nom}_id"]
        D[f"{nom}_split"] = np.array([split[i] for i in ids], dtype=np.int64)
        va = [lire_va(i) for i in ids]
        D[f"{nom}_va"] = np.array([(v[0], v[1]) for v in va], dtype=np.float32).reshape(-1, 2)
        D[f"{nom}_vah"] = np.array([(v[2], v[3]) for v in va], dtype=bool).reshape(-1, 2)
        print(f"  {nom}: {len(ids)} éléments, V/A humaine {D[f'{nom}_vah'][:, 0].sum()}")

    os.makedirs(CACHE, exist_ok=True)
    D["mus_split"] = retirer_doublons(D["mus_ia"], D["mus_split"])
    np.savez(f"{CACHE}/donnees_v2.npz", **D)
    return D


def charger(avec_vecteurs=True):
    """Renvoie D (tables d'indices + cibles) et X (vecteurs : audio, texte, mol)."""
    c = f"{CACHE}/donnees_v2.npz"
    sources = [f"{F}/{n}_ids.txt" for n in ["audio_clap", "texte_bge", "molecule_morgan"]] + [f"{U}/index.csv"]
    if os.path.exists(c) and all(os.path.getmtime(c) > os.path.getmtime(s) for s in sources if os.path.exists(s)):
        D = dict(np.load(c))
    else:
        D = construire_cache()
    X = {}
    if avec_vecteurs:
        X["audio"] = lire_vecteurs("audio_clap")[0]
        X["texte"] = lire_vecteurs("texte_bge")[0]
        if os.path.exists(f"{F}/molecule_morgan.npy"):
            X["mol"] = lire_vecteurs("molecule_morgan")[0]
    return D, X


def indices(D, nom, split, humaine=False):
    """Positions des lignes de la table `nom` dans un split (option : V/A humaine seulement)."""
    ok = D[f"{nom}_split"] == SPLITS.index(split)
    if humaine:
        ok &= D[f"{nom}_vah"][:, 0]
    return np.where(ok)[0]


def poids_va(D, nom, poids_lexique):
    """Poids de chaque cible V/A : 1 si humaine, `poids_lexique` si lexique, 0 si absente."""
    w = np.where(D[f"{nom}_vah"], 1.0, poids_lexique).astype(np.float32)
    w[np.isnan(D[f"{nom}_va"])] = 0
    return w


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


def encoder_textes(textes):
    """Vecteurs bge (normalisés) de textes qui ne sont pas dans unifie/texte (éval, démo).
    Même encodeur que l'étape 1 ; cache dans resultats/modele/cache/textes_bge.npz."""
    fichier = f"{CACHE}/textes_bge.npz"
    connus = {}
    if os.path.exists(fichier):
        z = np.load(fichier)
        connus = dict(zip(z["textes"], z["vecteurs"]))
    manquants = sorted(set(textes) - set(connus))
    if manquants:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")
        V = enc.encode(manquants, normalize_embeddings=True, batch_size=64)
        connus.update(zip(manquants, V))
        os.makedirs(CACHE, exist_ok=True)
        np.savez(fichier, textes=np.array(list(connus)), vecteurs=np.array(list(connus.values()), dtype=np.float32))
    return np.array([connus[t] for t in textes], dtype=np.float32)


if __name__ == "__main__":
    D, X = charger()
    for k, v in D.items():
        print(k, v.shape, v.dtype)
    for k, v in X.items():
        print("vecteurs", k, v.shape, v.dtype)
