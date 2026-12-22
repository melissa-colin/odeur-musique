"""Pseudo-paires musique -> odeur (il n'existe pas de vraies paires odeur-musique).

Idée (Music2Palette) : apparier automatiquement par l'émotion. Une musique et une odeur forment une paire si
deux critères concordent :
  1. leurs V/A sont proches (rangs centiles, calculés séparément par type et par origine, car la V/A d'un
     lexique et la V/A humaine n'ont pas la même échelle) ;
  2. leurs textes sont proches dans z : z texte de la légende de la musique et z texte de la fiche de l'odeur,
     chacun centré par la moyenne de son type (comme la démo).
Pour chaque musique et chaque type d'odeur : parmi les odeurs dont la V/A est à moins de --rayon, on prend les
--k plus proches en texte, et on ne garde la paire que si ce texte est aussi dans le top --q de TOUTES les odeurs
du type (sinon le critère texte ne concorde pas). Poids de confiance :
  w = (1 si V/A humaine, 0,5 si lexique) * (1 - dVA / rayon) * (rang texte - (1 - q)) / q      (entre 0 et 1)
Une odeur garde au plus --max_par_odeur musiques (les plus sûres), pour que quelques odeurs « passe-partout »
ne prennent pas toutes les paires.

Seulement train (pour l'entraînement) et val (pour choisir lambda_po) ; jamais le test. Les jeux d'éval humains
(Diatonic, Seeing Scent, goût) ne sont pas dans unifie/ : ils ne peuvent pas entrer.

  nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u pseudo_paires.py
Sortie : resultats/pseudo_paires/paires.npz (+ exemples.md, un aperçu lisible).
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

import donnees
from modele import charger_modele, choisir_gpu

p = argparse.ArgumentParser()
p.add_argument("--modele", default=f"{donnees.RACINE}/resultats/modele/drop03_p10")
p.add_argument("--sortie", default=f"{donnees.RACINE}/resultats/pseudo_paires")
p.add_argument("--rayon", type=float, default=0.1, help="distance V/A max (en rangs centiles)")
p.add_argument("--k", type=int, default=2, help="odeurs gardées par musique et par type")
p.add_argument("--q", type=float, default=0.05, help="le texte doit être dans le top q de toutes les odeurs du type")
p.add_argument("--max_par_odeur", type=int, default=200)
args = p.parse_args()

torch.set_grad_enabled(False)
device = choisir_gpu()
mod, cfg = charger_modele(args.modele, device)
D, X = donnees.charger()
idx = pd.read_csv(f"{donnees.U}/index.csv", keep_default_na=False, usecols=["id", "split"])
split_de = dict(zip(idx.id, idx.split))
t_ids = np.array(donnees.lire_vecteurs("texte_bge")[1])
t_split = np.array([split_de.get(i, "") for i in t_ids])
TYPES = {"PARFUM-": "parfum", "MATIERE-": "matiere", "ODEUR-": "odeur", "MOL-": "molecule"}


def Z(rangs):
    """z texte (brut, normalisé) des lignes de texte_bge."""
    return torch.cat([mod.encoder("texte", torch.as_tensor(np.array(X["texte"][rangs[i:i + 8192]]), device=device).float())
                      for i in range(0, len(rangs), 8192)])


def centile(x):
    return (rankdata(x) - 0.5) / len(x)


def va_centiles(va, groupes):
    """V et A en rangs centiles, calculés dans chaque groupe (type x origine)."""
    r = np.zeros_like(va)
    for g in np.unique(groupes):
        k = groupes == g
        r[k] = np.stack([centile(va[k, 0]), centile(va[k, 1])], 1)
    return r


os.makedirs(args.sortie, exist_ok=True)
sorties, md = {}, ["# Pseudo-paires musique -> odeur : exemples", "", f"Options : {vars(args)}", ""]
for split in ["train", "val"]:
    # ---- musiques du split avec une V/A
    km = donnees.indices(D, "mus", split)
    km = km[~np.isnan(D["mus_va"][km]).any(1)]
    hum = D["mus_vah"][km, 0]
    va_m = va_centiles(D["mus_va"][km], hum.astype(int))
    zm = Z(D["mus_it"][km])
    zm = F.normalize(zm - zm.mean(0), dim=-1)
    va_m_t = torch.as_tensor(va_m, device=device).float()

    # ---- odeurs du split avec une V/A, par type
    P = {k: [] for k in ["mus", "od", "w", "dva", "sim"]}
    for pref, typ in TYPES.items():
        r = np.where(np.char.startswith(t_ids, pref) & (t_split == split))[0]
        va = np.array([donnees.lire_va(i) for i in t_ids[r]], dtype=object)
        ok = ~np.isnan(va[:, :2].astype(float)).any(1)
        r, va = r[ok], va[ok]
        va_o = va_centiles(va[:, :2].astype(float), va[:, 2].astype(int))
        zo = Z(r)
        zo = F.normalize(zo - zo.mean(0), dim=-1)
        va_o_t = torch.as_tensor(va_o, device=device).float()
        for b in range(0, len(km), 4096):
            S = zm[b:b + 4096] @ zo.T
            dva = torch.cdist(va_m_t[b:b + 4096], va_o_t)
            Sva = S.masked_fill(dva > args.rayon, -9)  # seulement les odeurs proches en V/A
            s, j = Sva.topk(min(args.k, S.shape[1]), dim=1)
            rang = (S[:, None, :] < s[:, :, None]).sum(-1) / S.shape[1]  # rang centile du texte parmi toutes les odeurs
            garde = (rang > 1 - args.q) & (s > -9)  # le texte concorde : top q de toutes les odeurs du type
            d = dva.gather(1, j)
            w = (rang - (1 - args.q)) / args.q * (1 - d / args.rayon)
            w = w * torch.where(torch.as_tensor(hum[b:b + 4096], device=device), 1.0, 0.5)[:, None]
            i0, i1 = torch.where(garde)
            P["mus"].append(km[b:b + 4096][i0.cpu().numpy()])
            P["od"].append(r[j[i0, i1].cpu().numpy()])
            for nom, v in [("w", w), ("dva", d), ("sim", s)]:
                P[nom].append(v[i0, i1].float().cpu().numpy())
        print(f"{split} {typ} : {len(r)} odeurs, {sum(len(x) for x in P['mus'])} paires (cumul)")
    P = {k: np.concatenate(v) for k, v in P.items()}

    # ---- au plus max_par_odeur musiques par odeur (les plus sûres)
    o = np.lexsort((-P["w"], P["od"]))
    rang_dans_odeur = np.arange(len(o)) - np.searchsorted(P["od"][o], P["od"][o])
    garde = np.sort(o[rang_dans_odeur < args.max_par_odeur])
    P = {k: v[garde] for k, v in P.items()}
    sorties[split] = P
    types = np.array([TYPES[t.split("-")[0] + "-"] for t in t_ids[P["od"]]])
    print(f"{split} : {len(km)} musiques, {len(P['mus'])} paires gardées, {len(np.unique(P['mus']))} musiques "
          f"et {len(np.unique(P['od']))} odeurs distinctes ; par type {dict(zip(*np.unique(types, return_counts=True)))} ; "
          f"poids moyen {P['w'].mean():.2f}")
    md += [f"## {split}", "", f"{len(km)} musiques avec V/A ; {len(P['mus'])} paires ; {len(np.unique(P['mus']))} musiques "
           f"et {len(np.unique(P['od']))} odeurs distinctes ; par type {dict(zip(*np.unique(types, return_counts=True)))} ; "
           f"poids moyen {P['w'].mean():.2f}", ""]
    if split == "train":
        for j in np.random.default_rng(0).choice(len(P["mus"]), 15, replace=False):
            md += [f"- w = {P['w'][j]:.2f}, dVA = {P['dva'][j]:.3f}, cos texte = {P['sim'][j]:.2f}",
                   f"  - musique `{D['mus_id'][P['mus'][j]]}` : {donnees.lire_texte(D['mus_id'][P['mus'][j]], 150)}",
                   f"  - odeur `{t_ids[P['od'][j]]}` : {donnees.lire_texte(t_ids[P['od'][j]], 150)}"]
        md.append("")

# fichier : positions dans la table mus de donnees.py (-> mus_ia pour l'audio) et lignes de texte_bge des odeurs
out = {}
for split, P in sorties.items():
    out |= {f"{split}_mus": P["mus"], f"{split}_od": P["od"], f"{split}_w": P["w"].astype(np.float32),
            f"{split}_dva": P["dva"], f"{split}_sim": P["sim"],
            f"{split}_mus_id": D["mus_id"][P["mus"]], f"{split}_od_id": t_ids[P["od"]]}
np.savez(f"{args.sortie}/paires.npz", **out)
open(f"{args.sortie}/exemples.md", "w").write("\n".join(md))
print("->", f"{args.sortie}/paires.npz")
