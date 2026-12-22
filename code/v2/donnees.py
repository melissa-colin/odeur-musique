"""Données brutes de la v2 : plus aucun vecteur précalculé pour l'audio, le texte et les molécules.

Un pas d'entraînement a besoin de trois sous-lots, comme en v1 :
  mus  : paires (audio de la musique, texte de la musique)  -- on y ajoute quelques musiques à V/A humaine,
         sinon elles ne feraient qu'environ 1 % du lot et leur V/A serait noyée par celle du lexique
  mol  : paires (graphe de la molécule, texte de la molécule)
  parf : textes de parfums qui ont des familles Parfumo

Le découpage train/val/test est **exactement celui de la v1** : on relit son cache
`resultats/modele/cache/donnees.npz` (tirage 90/5/5 sur le sha1 de l'ID, et les doublons audio de val/test déjà
retirés). On ne recalcule rien : les comparaisons restent valables.

Tout le travail CPU (ffmpeg, mel de CLAP, tokenisation, lecture du graphe avec RDKit) est fait dans les
processus du DataLoader. Un élément du Dataset est un **pas entier**, pas un exemple : c'est le plus simple pour
mélanger trois sous-lots de tailles différentes dans un même pas.
"""
import os
import sys
import json
import importlib.util
import numpy as np
import torch
from scipy.signal import resample_poly

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(os.path.dirname(ICI))
sys.path.insert(0, ICI)  # code/v2 d'abord : final/code a lui aussi un donnees.py et un modele.py
sys.path.append(f"{PROJET}/final/code")
sys.path.append(f"{PROJET}/code/decodeurs")
import features  # noqa: E402

SR_MG = 32000      # MusicGen / EnCodec
DUREE = features.DUREE
N_48 = features.SR * DUREE
N_32 = SR_MG * DUREE
LONG_TEXTE = 256   # jetons bge gardés d'une fiche
LONG_FICHE = 64    # jetons écrits par le décodeur texte (comme code/decodeurs/texte.py)


def _module(nom, chemin):
    """Charge un fichier .py sous un nom choisi. Nécessaire pour final/code/donnees.py : il s'appelle `donnees`
    comme celui-ci, et on veut les deux en même temps."""
    s = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(s)
    sys.modules[nom] = m
    s.loader.exec_module(m)
    return m


V1 = _module("donnees_v1", f"{PROJET}/final/code/donnees.py")
RACINE, U, ACCORDS, SPLITS = V1.RACINE, V1.U, V1.ACCORDS, V1.SPLITS
indices = V1.indices


def tables():
    """Les tables d'indices et de cibles de la v1 (mus / mol / parf : lignes, IDs, split, familles, V/A)."""
    return V1.charger()[0]


# ---------------------------------------------------------------- fichiers bruts

def table_audio():
    """id -> (chemin du fichier audio, durée, a des légendes). Lu une fois dans le processus principal."""
    import pandas as pd
    idx = pd.read_csv(f"{U}/index.csv", keep_default_na=False, dtype=str)
    idx = idx[idx.audio == "True"]
    return {r.id: (f"{U}/audio/{r.id}{r.ext_audio}", r.duree_s, r.legendes == "True") for r in idx.itertuples()}


def debut_extrait(i, duree_s, a_legendes):
    """Même extrait qu'en v1 : pour JMC le début de la tranche de la 1re légende, sinon le milieu du morceau."""
    if i.startswith("JMC-") and a_legendes:
        try:
            with open(f"{U}/legendes/{i}.jsonl") as f:
                return float(json.loads(f.readline())["debut"])
        except OSError:
            return 0.0
    try:
        return max(0.0, float(duree_s) / 2 - DUREE / 2)
    except ValueError:
        return 0.0


def lire_texte(i):
    try:
        return " ".join(open(f"{U}/texte/{i}.txt", encoding="utf-8").read().split())
    except OSError:
        return ""


def lire_smiles(i):
    try:
        return open(f"{U}/molecule/{i}.smi").read().strip()
    except OSError:
        return ""


# ---------------------------------------------------------------- audio -> mel CLAP + 32 kHz pour EnCodec

_FE = None  # extracteur mel de CLAP, un par processus du DataLoader


def audio_un(chemin, debut):
    """-> (mel de CLAP, is_longer, audio 32 kHz de 10 s). Un seul appel à ffmpeg : les 48 kHz servent à CLAP et
    sont rééchantillonnés en 32 kHz (2/3) pour EnCodec."""
    global _FE
    if _FE is None:
        from transformers import ClapFeatureExtractor
        torch.set_num_threads(1)
        _FE = ClapFeatureExtractor.from_pretrained(features.CLAP)
    y = features.decode(chemin, debut)
    if len(y) < features.SR and debut > 0:
        y = features.decode(chemin, 0.0)
    y = np.pad(y, (0, max(0, N_48 - len(y))))[:N_48]
    inp = _FE(y, sampling_rate=features.SR, return_tensors="np")
    y32 = resample_poly(y, 2, 3).astype(np.float32)
    return inp["input_features"][0], inp["is_longer"][0], np.pad(y32, (0, max(0, N_32 - len(y32))))[:N_32]


def lot_audio(taches):
    m, l, y = zip(*[audio_un(c, d) for c, d in taches])
    return {"mels": torch.from_numpy(np.stack(m)), "longer": torch.from_numpy(np.stack(l)),
            "y32": torch.from_numpy(np.stack(y))}


# ---------------------------------------------------------------- textes

_TOK = {}


def tokeniseur(nom):
    if nom not in _TOK:
        from transformers import AutoTokenizer
        _TOK[nom] = AutoTokenizer.from_pretrained(nom)
    return _TOK[nom]


def lot_texte(textes):
    """Entrée de bge (jetons + masque) et cible du décodeur texte (jetons distilgpt2, fin de phrase comprise)."""
    tb = tokeniseur(features.BGE)
    x = tb(list(textes), padding=True, truncation=True, max_length=LONG_TEXTE, return_tensors="pt")
    tg = tokeniseur("distilgpt2")
    fiches = tg(list(textes), truncation=True, max_length=LONG_FICHE - 1)["input_ids"]
    return {"ids": x["input_ids"], "masque": x["attention_mask"],
            "fiches": [j + [tg.eos_token_id] for j in fiches]}


# ---------------------------------------------------------------- molécules : SMILES -> graphe

ATOMES = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C N O F P S Cl Br I, puis « autre »
CHARGES = [-2, -1, 0, 1, 2]


def _un_parmi(v, liste):
    t = [0.0] * (len(liste) + 1)
    t[liste.index(v) if v in liste else len(liste)] = 1.0
    return t


def graphe(smiles):
    """SMILES -> (atomes (n, 29), liaisons (e, 6), arêtes (2, e)). RDKit ne sert qu'à lire le graphe. Un SMILES
    illisible donne un atome unique sans liaison (le réseau voit alors une molécule « vide »)."""
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(smiles)
    except ImportError:
        m = None
    if m is None or m.GetNumAtoms() == 0:
        return np.zeros((1, 29), np.float32), np.zeros((0, 6), np.float32), np.zeros((2, 0), np.int64)
    A = np.array([_un_parmi(a.GetAtomicNum(), ATOMES) + _un_parmi(a.GetDegree(), [0, 1, 2, 3, 4])
                  + _un_parmi(a.GetFormalCharge(), CHARGES) + [float(a.GetIsAromatic())]
                  + _un_parmi(a.GetTotalNumHs(), [0, 1, 2, 3]) + [float(a.IsInRing())]
                  for a in m.GetAtoms()], np.float32)
    types = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
    dep, arr, L = [], [], []
    for b in m.GetBonds():
        t = _un_parmi(str(b.GetBondType()), types)[:4] + [float(b.GetIsConjugated()), float(b.IsInRing())]
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        dep += [i, j]
        arr += [j, i]
        L += [t, t]  # graphe non orienté : chaque liaison donne deux arêtes
    liaisons = np.array(L, np.float32) if L else np.zeros((0, 6), np.float32)
    return A, liaisons, np.array([dep, arr], np.int64)


def lot_molecule(smiles, vocab):
    """Les graphes d'un lot sont empilés dans un seul grand graphe (`lot` dit de quelle molécule vient l'atome)."""
    gs = [graphe(s) for s in smiles]
    A, L, E, lot, d = [], [], [], [], 0
    for k, (a, l, e) in enumerate(gs):
        A.append(a)
        L.append(l)
        E.append(e + d)
        lot.append(np.full(len(a), k, np.int64))
        d += len(a)
    import molecule as dec_mol
    return {"atomes": torch.from_numpy(np.concatenate(A)), "liaisons": torch.from_numpy(np.concatenate(L)),
            "aretes": torch.from_numpy(np.concatenate(E, 1)), "lot": torch.from_numpy(np.concatenate(lot)),
            "n": len(gs), "smiles": dec_mol.coder(smiles, vocab)}


def vocabulaire_smiles(D):
    """Vocabulaire de caractères construit sur les molécules du train (comme code/decodeurs/molecule.py)."""
    import molecule as dec_mol
    ids = D["mol_id"][indices(D, "mol", "train")]
    return dec_mol.vocabulaire([s for s in (lire_smiles(i) for i in ids) if s])


# ---------------------------------------------------------------- un pas = un élément du Dataset

class Lots(torch.utils.data.Dataset):
    """Un élément = le lot complet d'un pas (musiques + molécules + parfums). Les paires musique suivent une
    permutation par époque ; les deux autres tables sont tirées au hasard, elles sont bien plus petites."""

    def __init__(self, D, split, vocab, n_mus=24, n_mol=8, n_parf=16, n_mush=8, graine=0, epoque=0, n_pas=0):
        self.D, self.vocab, self.split = D, vocab, split
        self.n = {"mus": n_mus, "mol": n_mol, "parf": n_parf, "mush": n_mush}
        self.graine, self.epoque = graine, epoque
        self.I = {k: indices(D, k, split) for k in ["mus", "mol", "parf"]}
        self.I["mush"] = indices(D, "mus", split, humaine=True)
        self.perm = np.random.default_rng(1000 * graine + epoque).permutation(self.I["mus"])
        self.n_pas = n_pas or len(self.perm) // n_mus
        self.audio = table_audio()

    def __len__(self):
        return self.n_pas

    def __getitem__(self, pas):
        rng = np.random.default_rng((1000 * self.graine + self.epoque) * 10 ** 6 + pas)
        D, b = self.D, {}
        # musiques : la tranche de la permutation + quelques musiques à V/A humaine
        k = np.concatenate([self.perm[pas * self.n["mus"]:(pas + 1) * self.n["mus"]],
                            rng.choice(self.I["mush"], min(self.n["mush"], len(self.I["mush"])), replace=False)])
        ids = D["mus_id"][k]
        taches = []
        for i in ids:
            c, d, lg = self.audio.get(i, (None, "", False))
            taches.append((c, debut_extrait(i, d, lg)))
        b["mus"] = lot_audio(taches) | {"id": ids}
        b["mus_txt"] = lot_texte([lire_texte(i) for i in ids])
        b["mus_va"], b["mus_vah"] = D["mus_va"][k], D["mus_vah"][k]

        k = rng.choice(self.I["mol"], min(self.n["mol"], len(self.I["mol"])), replace=False)
        ids = D["mol_id"][k]
        b["mol"] = lot_molecule([lire_smiles(i) for i in ids], self.vocab)
        b["mol_txt"] = lot_texte([lire_texte(i) for i in ids])
        b["mol_va"], b["mol_vah"] = D["mol_va"][k], D["mol_vah"][k]

        k = rng.choice(self.I["parf"], min(self.n["parf"], len(self.I["parf"])), replace=False)
        b["parf_txt"] = lot_texte([lire_texte(i) for i in D["parf_id"][k]])
        b["parf_fam"] = D["parf_fam"][k]
        b["parf_va"], b["parf_vah"] = D["parf_va"][k], D["parf_vah"][k]
        return b


def chargeur(lots, processus=8):
    """batch_size=None : un élément du Dataset est déjà un lot entier. collate_fn ne touche à rien (sans lui,
    torch convertirait les tableaux numpy des cibles en tenseurs)."""
    return torch.utils.data.DataLoader(lots, batch_size=None, num_workers=processus, shuffle=False,
                                       collate_fn=lambda b: b, persistent_workers=False,
                                       prefetch_factor=2 if processus else None)


def sur(b, device):
    """Déplace les tenseurs d'un lot sur la carte (les listes de jetons restent côté CPU)."""
    if torch.is_tensor(b):
        return b.to(device, non_blocking=True)
    if isinstance(b, dict):
        return {k: sur(v, device) for k, v in b.items()}
    return b


def poids_va(va, vah, poids_lexique=0.2):
    """Poids de chaque cible V/A : 1 si elle est humaine, 0,2 si elle vient du lexique, 0 si elle manque."""
    w = np.where(vah, 1.0, poids_lexique).astype(np.float32)
    w[np.isnan(va)] = 0
    return np.nan_to_num(va).astype(np.float32), w
