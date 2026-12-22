"""Prépare les fichiers de la démo (à lancer sur deepeirb, puis rapatrier) :
  <sortie>/modele_final/  modele.pt + config.json (copiés depuis --modele) + calibration_c.npz
  <sortie>/demo/vecteurs_odeurs.npz : z (centrés par type) et c de toutes les odeurs + noms lisibles + z moyens
  <sortie>/demo/musiques.npz : z audio (centrés) d'un sous-ensemble de musiques + légendes (sens odeur -> musique)

  nice -n 19 /data1/mcolin006/conda/bin/conda run -n odeur python exporter_demo.py --modele ../../resultats/modele/base

Comparer des z de modalités différentes : z_centré = normalize(encoder(m, x) - moy_<type>), puis produit scalaire.
Les z stockés ici sont déjà centrés ; une requête doit être centrée avec la moyenne de son type (moy_audio,
moy_texte_musique, moy_parfum, moy_molecule...), voir journal/04_ameliorations.md.
"""
import os
import shutil
import argparse
import numpy as np
import torch

import donnees
from modele import charger_modele, choisir_gpu

p = argparse.ArgumentParser()
p.add_argument("--modele", default=f"{donnees.RACINE}/resultats/modele/base")
p.add_argument("--sortie", default=f"{donnees.RACINE}/resultats")
args = p.parse_args()

torch.set_num_threads(8)
torch.set_grad_enabled(False)
device = choisir_gpu()
mod, cfg = charger_modele(args.modele, device)
D, X = donnees.charger()

os.makedirs(f"{args.sortie}/modele_final", exist_ok=True)
os.makedirs(f"{args.sortie}/demo", exist_ok=True)
for f in ["modele.pt", "config.json", "pertes.csv", "resultats.json", "rapport.md"]:
    if os.path.exists(f"{args.modele}/{f}"):
        shutil.copy(f"{args.modele}/{f}", f"{args.sortie}/modele_final/{f}")


@torch.no_grad()
def Z(m, x, bloc=8192):
    return torch.cat([mod.encoder(m, torch.as_tensor(np.array(x[i:i + bloc]), device=device).float())
                      for i in range(0, len(x), bloc)])


def centrer(z, moy):
    return torch.nn.functional.normalize(z - moy, dim=-1)


t_ids = np.array(donnees.lire_vecteurs("texte_bge")[1])
groupes = {}  # type -> (ids, z)
for pref, typ in [("PARFUM-", "parfum"), ("MATIERE-", "matiere"), ("ODEUR-", "odeur")]:
    r = np.where(np.char.startswith(t_ids, pref))[0]
    groupes[typ] = (t_ids[r], Z("texte", X["texte"][r]))
if "mol" in cfg["modalites"]:
    groupes["molecule"] = (D["mol_id"], Z("mol", X["mol"][D["mol_im"]]))
else:
    r = np.where(np.char.startswith(t_ids, "MOL-"))[0]
    groupes["molecule"] = (t_ids[r], Z("texte", X["texte"][r]))

# z moyen des audios et des textes de musique (échantillon du train) pour centrer les requêtes
k = donnees.indices(D, "mus", "train")
k = np.random.default_rng(0).choice(k, size=min(20000, len(k)), replace=False)
za = Z("audio", X["audio"][D["mus_ia"][k]])
moy_audio = za.mean(0)
moy_texte_mus = Z("texte", X["texte"][D["mus_it"][k]]).mean(0)
moy = {"moy_audio": moy_audio.cpu().numpy(), "moy_texte_musique": moy_texte_mus.cpu().numpy()}
if "mol" in cfg["modalites"]:  # texte des molécules (≠ z Morgan) : pour une requête « texte de molécule »
    moy["moy_texte_molecule"] = Z("texte", X["texte"][D["mol_it"]]).mean(0).cpu().numpy()

ids, types, noms, zs, cs = [], [], [], [], []
for typ, (i, z) in groupes.items():
    moy[f"moy_{typ}"] = z.mean(0).cpu().numpy()
    zc = centrer(z, z.mean(0))  # centrage par type (anti-hubs)
    ids += list(i)
    types += [typ] * len(i)
    zs.append(zc.cpu().numpy())
    cs.append(torch.sigmoid(mod.c(z)).cpu().numpy())
    print(typ, len(i))
for i, typ in zip(ids, types):
    fam = donnees.lire_familles(i) if typ == "parfum" else []
    noms.append(f"{donnees.lire_texte(i, 100)}" + (f" [{', '.join(fam)}]" if fam else ""))

np.savez_compressed(f"{args.sortie}/demo/vecteurs_odeurs.npz", ids=np.array(ids), types=np.array(types),
                    noms=np.array(noms), z=np.concatenate(zs).astype(np.float16), c=np.concatenate(cs).astype(np.float16),
                    familles=np.array(cfg["familles"]), **moy)

# calibration de c depuis l'audio : moyenne / écart-type des logits sur 5000 musiques du test
# (la branche familles n'est supervisée que sur des parfums : depuis l'audio, on lit c relativement à la musique moyenne)
k = donnees.indices(D, "mus", "test")
k = np.random.default_rng(1).choice(k, size=min(5000, len(k)), replace=False)
logits = mod.c(Z("audio", X["audio"][D["mus_ia"][k]])).cpu().numpy()
np.savez(f"{args.sortie}/modele_final/calibration_c.npz", moyenne=logits.mean(0), ecart_type=logits.std(0),
         n=len(k), familles=np.array(cfg["familles"]))

# musiques pour le sens odeur -> musique : sous-ensemble équilibré, sources aux légendes riches d'abord
QUOTAS = {"MUSICCAPS": 6000, "SONGDESC": 1000, "MTT": 15000, "WIKIMUTE": 8500, "JMC": 12000,
          "MTG": 4000, "MERGE": 2000, "EMID": 1000, "DEAM": 1000}
import pandas as pd
idx = pd.read_csv(f"{donnees.U}/index.csv", keep_default_na=False, usecols=["id", "sources"])
srcs = dict(zip(idx.id, idx.sources))
ok = np.where(D["mus_split"] >= 0)[0]  # sans les doublons retirés du val/test
src = np.array(["SONGDESC" if "SONGDESC" in srcs[i] else i.split("-")[0] for i in D["mus_id"][ok]])
rng = np.random.default_rng(0)
choix = []
for s, n in QUOTAS.items():
    r = ok[src == s]
    choix.append(np.sort(rng.choice(r, size=min(n, len(r)), replace=False)))
    print("musiques", s, len(choix[-1]))
choix = np.concatenate(choix)
zm = centrer(Z("audio", X["audio"][D["mus_ia"][choix]]), moy_audio)
m_ids = D["mus_id"][choix]
np.savez_compressed(f"{args.sortie}/demo/musiques.npz", id=m_ids, z=zm.cpu().numpy().astype(np.float16),
                    legende=np.array([donnees.lire_texte(i, 300) for i in m_ids]),
                    source=np.array(["SONGDESC" if "SONGDESC" in srcs[i] else i.split("-")[0] for i in m_ids]))
print("->", f"{args.sortie}/modele_final", f"{args.sortie}/demo/vecteurs_odeurs.npz", f"{args.sortie}/demo/musiques.npz")
