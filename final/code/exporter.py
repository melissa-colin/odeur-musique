"""Prépare les fichiers de la démo (sur deepeirb, puis à rapatrier dans final/demo/) :
  vecteurs_odeurs.npz : z (centrés par type) et c de toutes les odeurs, noms lisibles, z moyens de chaque type
  musiques.npz        : z audio (centrés) d'environ 49 000 musiques et leurs légendes (sens odeur -> musique)
  musiques_hubs.npy   : « popularité » de chaque musique (proche de toutes les odeurs), retirée du score dans la démo
  calibration_c.npz   : moyenne / écart-type des logits de c sur 5000 musiques du test

  python exporter.py --modele ../../resultats/modele/drop03_p10 --sortie ../../resultats/demo

Comparer des z de modalités différentes : z_centré = normalize(z - moy_<type>), puis produit scalaire. Les z stockés
ici sont déjà centrés ; une requête est centrée avec la moyenne de son type (moy_audio, moy_parfum...).
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import donnees
from modele import charger_modele, choisir_gpu

p = argparse.ArgumentParser()
p.add_argument("--modele", default=f"{donnees.RACINE}/resultats/modele/drop03_p10")
p.add_argument("--sortie", default=f"{donnees.RACINE}/resultats/demo")
args = p.parse_args()
os.makedirs(args.sortie, exist_ok=True)

torch.set_grad_enabled(False)
device = choisir_gpu()
mod, cfg = charger_modele(args.modele, device)
D, X = donnees.charger()
PARASITES = ["PARFUM-URL"]  # ligne d'en-tête du scraping (« top notes, middle notes, base notes »), pas un parfum


def Z(m, x, bloc=8192):
    return torch.cat([mod.encoder(m, torch.as_tensor(np.array(x[i:i + bloc]), device=device).float())
                      for i in range(0, len(x), bloc)])


# odeurs : textes des parfums, matières premières et odeurs nommées ; empreintes de Morgan des molécules
t_ids = np.array(donnees.lire_vecteurs("texte_bge")[1])
groupes = {}
for pref, typ in [("PARFUM-", "parfum"), ("MATIERE-", "matiere"), ("ODEUR-", "odeur")]:
    r = np.where(np.char.startswith(t_ids, pref) & ~np.isin(t_ids, PARASITES))[0]
    groupes[typ] = (t_ids[r], Z("texte", X["texte"][r]))
groupes["molecule"] = (D["mol_id"], Z("mol", X["mol"][D["mol_im"]]))

# z moyen des audios et des textes de musique (20 000 musiques du train) pour centrer les requêtes
k = donnees.indices(D, "mus", "train")
k = np.random.default_rng(0).choice(k, size=min(20000, len(k)), replace=False)
moy_audio = Z("audio", X["audio"][D["mus_ia"][k]]).mean(0)
moy = {"moy_audio": moy_audio.cpu().numpy(),
       "moy_texte_musique": Z("texte", X["texte"][D["mus_it"][k]]).mean(0).cpu().numpy(),
       "moy_texte_molecule": Z("texte", X["texte"][D["mol_it"]]).mean(0).cpu().numpy()}

ids, types, noms, zs, cs = [], [], [], [], []
for typ, (i, z) in groupes.items():
    moy[f"moy_{typ}"] = z.mean(0).cpu().numpy()
    ids += list(i)
    types += [typ] * len(i)
    zs.append(F.normalize(z - z.mean(0), dim=-1).cpu().numpy())  # centrage par type (anti-hubs)
    cs.append(torch.sigmoid(mod.c(z)).cpu().numpy())
for i, typ in zip(ids, types):
    fam = donnees.lire_familles(i) if typ == "parfum" else []
    noms.append(donnees.lire_texte(i, 100) + (f" [{', '.join(fam)}]" if fam else ""))
Zo = np.concatenate(zs).astype(np.float16)
np.savez_compressed(f"{args.sortie}/vecteurs_odeurs.npz", ids=np.array(ids), types=np.array(types), noms=np.array(noms),
                    z=Zo, c=np.concatenate(cs).astype(np.float16), familles=np.array(cfg["familles"]), **moy)

# calibration de c depuis l'audio : la branche familles n'a vu que des parfums, et sigmoid(c) est haute pour presque
# toutes les musiques ; la démo lit donc c relativement à la musique moyenne
k = donnees.indices(D, "mus", "test")
k = np.random.default_rng(1).choice(k, size=min(5000, len(k)), replace=False)
logits = mod.c(Z("audio", X["audio"][D["mus_ia"][k]])).cpu().numpy()
np.savez(f"{args.sortie}/calibration_c.npz", moyenne=logits.mean(0), ecart_type=logits.std(0), n=len(k),
         familles=np.array(cfg["familles"]))

# musiques pour le sens odeur -> musique : sous-ensemble équilibré, les sources aux légendes riches d'abord
QUOTAS = {"MUSICCAPS": 6000, "SONGDESC": 1000, "MTT": 15000, "WIKIMUTE": 8500, "JMC": 12000,
          "MTG": 4000, "MERGE": 2000, "EMID": 1000, "DEAM": 1000}
idx = pd.read_csv(f"{donnees.U}/index.csv", keep_default_na=False, usecols=["id", "sources"])
srcs = dict(zip(idx.id, idx.sources))
source = lambda i: "SONGDESC" if "SONGDESC" in srcs[i] else i.split("-")[0]
ok = np.where(D["mus_split"] >= 0)[0]  # sans les doublons retirés du val/test
src = np.array([source(i) for i in D["mus_id"][ok]])
rng = np.random.default_rng(0)
choix = np.concatenate([np.sort(rng.choice(ok[src == s], size=min(n, (src == s).sum()), replace=False))
                        for s, n in QUOTAS.items()])
Zm = F.normalize(Z("audio", X["audio"][D["mus_ia"][choix]]) - moy_audio, dim=-1).cpu().numpy().astype(np.float16)
m_ids = D["mus_id"][choix]
np.savez_compressed(f"{args.sortie}/musiques.npz", id=m_ids, z=Zm, source=np.array([source(i) for i in m_ids]),
                    legende=np.array([donnees.lire_texte(i, 300) for i in m_ids]))

# hubs (idée de CSLS) : pour chaque musique, cosinus moyen avec ses 10 odeurs les plus proches parmi 2000 au hasard
Zm, Zo = Zm.astype(np.float32), Zo.astype(np.float32)
o = Zo[np.random.default_rng(0).choice(len(Zo), min(2000, len(Zo)), replace=False)]
np.save(f"{args.sortie}/musiques_hubs.npy", np.concatenate(
    [np.sort(Zm[i:i + 5000] @ o.T, axis=1)[:, -10:].mean(1) for i in range(0, len(Zm), 5000)]).astype(np.float32))
print("->", args.sortie)
