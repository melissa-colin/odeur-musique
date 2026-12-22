"""Ce qui sert aux deux décodeurs génératifs (z -> fiche texte, z -> SMILES) : chemins, données, z d'une requête.

Les z utilisés ici sont les z **centrés par type** de `final/demo/` (comme dans demo.py) : c'est la seule forme
dans laquelle les modalités sont comparables entre elles.
"""
import os
import re
import sys
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(os.path.dirname(ICI))
FINAL = f"{PROJET}/final"
sys.path.insert(0, f"{FINAL}/code")
import features                                   # noqa: E402
from modele import charger_modele, choisir_gpu    # noqa: E402

# sur deepeirb : les fiches complètes (unifie/texte/) et les SMILES (unifie/molecule/). Absent sur le PC.
RACINE = os.environ.get("ODEUR_RACINE", "/data1/mcolin006/odeur-musique")
SORTIE = f"{RACINE}/resultats/decodeurs" if os.path.isdir(RACINE) else f"{PROJET}/resultats/decodeurs"

# quelques mots français traduits avant bge, qui est anglais (repris de demo.py)
FR_EN = {"rose": "rose", "vanille": "vanilla", "bois": "wood", "boisé": "woody", "fumé": "smoky", "cuir": "leather",
         "agrumes": "citrus", "frais": "fresh", "fraîche": "fresh", "menthe": "mint", "doux": "soft sweet",
         "douce": "soft sweet", "sucré": "sweet", "sucrée": "sweet", "citron": "lemon", "jasmin": "jasmine",
         "musc": "musk", "ambre": "amber", "épicé": "spicy", "poivre": "pepper", "cannelle": "cinnamon",
         "vert": "green", "terre": "earth", "mousse": "moss", "marin": "marine", "fruité": "fruity",
         "fleur": "flower", "floral": "floral", "poudré": "powdery", "encens": "incense", "miel": "honey",
         "café": "coffee", "chocolat": "chocolate", "lavande": "lavender", "pin": "pine", "résine": "resin",
         "et": "and", "avec": "with", "de": "of", "brûlé": "burnt", "pluie": "rain", "fumée": "smoke"}

try:
    import rdkit  # noqa: F401
    RDKIT = True
except ImportError:  # absent du PC, présent dans l'env `odeur` de deepeirb
    RDKIT = False

_V = None


def vecteurs():
    """Les deux fichiers de la démo : odeurs (z, c, extrait de fiche) et musiques (z, légende)."""
    global _V
    if _V is None:
        _V = (np.load(f"{FINAL}/demo/vecteurs_odeurs.npz"), np.load(f"{FINAL}/demo/musiques.npz"))
    return _V


def lire(chemin, defaut=""):
    try:
        return " ".join(open(chemin, encoding="utf-8").read().split())
    except OSError:
        return defaut


def en_test(ids, part=20):
    """Découpage reproductible, qui ne dépend que de l'ID : 1 élément sur `part` va dans le test."""
    return np.array([int(hashlib.md5(i.encode()).hexdigest()[:8], 16) % part == 0 for i in ids])


def donnees_texte():
    """(ids, z, textes) des odeurs et des musiques. Sur deepeirb la fiche complète remplace l'extrait du .npz."""
    V, M = vecteurs()
    ids = np.concatenate([V["ids"], M["id"]])
    z = np.concatenate([V["z"], M["z"]]).astype(np.float32)
    textes = list(V["noms"]) + list(M["legende"])
    if os.path.isdir(f"{RACINE}/unifie/texte"):
        textes = [lire(f"{RACINE}/unifie/texte/{i}.txt", t) for i, t in zip(ids, textes)]
    return ids, z, textes


def donnees_molecule():
    """(ids, z, smiles) des molécules. Les SMILES ne sont que sur deepeirb : liste vide sur le PC."""
    V = vecteurs()[0]
    r = np.where(V["types"] == "molecule")[0]
    ids, z = V["ids"][r], V["z"][r].astype(np.float32)
    smi = [lire(f"{RACINE}/unifie/molecule/{i}.smi") for i in ids]
    ok = [k for k, s in enumerate(smi) if s]
    return ids[ok], z[ok], [smi[k] for k in ok]


def options_requete(p, centre="parfum"):
    """Les trois façons de donner une requête, communes aux deux décodeurs."""
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--texte")
    g.add_argument("--id")
    g.add_argument("--audio")
    p.add_argument("--centre", default=centre,
                   choices=["parfum", "matiere", "odeur", "molecule", "audio", "texte_musique", "texte_molecule"])


@torch.no_grad()
def z_requete(args, device="cpu"):
    """--texte / --id / --audio -> (titre, z centré), exactement comme demo.py."""
    V, M = vecteurs()
    if args.id is not None:
        j = np.where(V["ids"] == args.id)[0]
        if len(j):
            return f"{args.id} ({V['types'][j[0]]}) : {V['noms'][j[0]][:90]}", V["z"][j[0]].astype(np.float32)
        j = np.where(M["id"] == args.id)[0]
        if len(j) == 0:
            sys.exit(f"id inconnu : {args.id}")
        return f"{args.id} (musique) : {M['legende'][j[0]][:90]}", M["z"][j[0]].astype(np.float32)
    mod = charger_modele(FINAL)[0]  # notre modèle est petit : sur CPU
    if args.texte is not None:
        t = "".join(FR_EN.get(m, m) for m in re.findall(r"\w+|\W+", args.texte.lower()))
        t = t if t.startswith("sensory:") else "sensory: " + t  # les fiches d'entraînement commencent ainsi
        titre, moy = f"texte « {t} »", V[f"moy_{args.centre}"]
        z = mod.encoder("texte", torch.from_numpy(features.bge([t], device)))[0]
    else:
        x = features.clap_fichier(args.audio, features.charger_clap(device))
        titre, moy = f"audio {args.audio}", V["moy_audio"]
        z = mod.encoder("audio", torch.from_numpy(x).float()[None])[0]
    return titre, F.normalize(z - torch.from_numpy(moy), dim=-1).numpy()


def empreinte(smiles):
    """Empreinte de Morgan du SMILES ; None s'il est invalide (ou si RDKit n'est pas là)."""
    try:
        return features.morgan(smiles)
    except ImportError:
        return None


def tanimoto(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))
