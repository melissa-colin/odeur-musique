"""Le conditionnement sert-il à quelque chose pour la musique ?

`rec_mus` stagne à 4,94 pendant que tout le reste apprend. Deux explications possibles, et une seule mesure les
sépare : comparer la perte obtenue avec le **vrai** z à celle obtenue avec un z qui ne veut rien dire.

  z vrai           : ce que le modèle apprend
  z mélangé        : le z d'une autre musique du lot (même distribution, mauvaise information)
  z nul            : aucune information
  z aléatoire      : du bruit normalisé

Si les quatre donnent la même perte, MusicGen **ignore** notre conditionnement : ce n'est pas un problème de
vitesse d'apprentissage, c'est que l'information n'arrive pas. Si le vrai z fait mieux, la branche musique
apprend, simplement lentement.

Tourne sur un point de sauvegarde pendant que l'entraînement continue (lecture seule, sans gradient) :
  python sonde_musique.py --point .../resultats/v2/base/dernier.pt --gpu 0 --lots 4
"""
import argparse
import torch
import numpy as np

import donnees
import modele

p = argparse.ArgumentParser()
p.add_argument("--point", default=f"{donnees.RACINE}/resultats/v2/base/dernier.pt")
p.add_argument("--gpu", type=int, default=0, help="carte à utiliser (l'entraînement occupe l'autre)")
p.add_argument("--lots", type=int, default=4, help="nombre de lots moyennés")
p.add_argument("--n_mus", type=int, default=16, help="musiques par lot (plus petit que l'entraînement : mémoire)")
p.add_argument("--split", default="val")
args = p.parse_args()

dev = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
D = donnees.tables()
vocab = donnees.vocabulaire_smiles(D)
mod, pt = modele.charger_point(args.point, dev, dev)
mg = mod.dec_musique.musicgen
print(f"point du pas {pt['pas_total']} (époque {pt['epoque']}), sur {dev}", flush=True)

lots = donnees.Lots(D, args.split, vocab, n_mus=args.n_mus, n_mol=4, n_parf=4, n_mush=0)
res = {k: [] for k in ["vrai", "mélangé", "nul", "aléatoire"]}

for i in range(args.lots):
    b = lots[i]
    e = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b["mus"].items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev != "cpu")):
        z = mod.encoder("audio", e)
        codes = modele.codes_encodec(mg, e["y32"])[:, :500]
        melange = z[torch.randperm(len(z), device=z.device)]
        bruit = torch.nn.functional.normalize(torch.randn_like(z), dim=-1)
        for nom, zz in [("vrai", z), ("mélangé", melange), ("nul", torch.zeros_like(z)), ("aléatoire", bruit)]:
            res[nom].append(float(mod.dec_musique.perte_musicgen(zz, codes)))
    print(f"  lot {i + 1}/{args.lots} : " + "  ".join(f"{k}={res[k][-1]:.4f}" for k in res), flush=True)

print(f"\nmoyennes sur {args.lots} lots de {args.n_mus} musiques ({args.split}) :")
for k, v in res.items():
    print(f"  {k:10s} {np.mean(v):.4f}  (écart-type {np.std(v):.4f})")
ecart = np.mean(res["mélangé"]) - np.mean(res["vrai"])
print(f"\nvrai z meilleur que z mélangé de {ecart:+.4f}")
print("  < 0,01 : MusicGen ignore le conditionnement, l'information n'arrive pas jusqu'à lui" if ecart < 0.01
      else "  le conditionnement porte de l'information : la branche musique apprend, lentement")
