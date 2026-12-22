"""Démo de la v2 : une entrée quelconque -> z -> une sortie dans les trois modalités.

  python demo.py --modele .../resultats/v2/base --texte "rose et vanille, doux"
  python demo.py --modele .../resultats/v2/base --audio ../../final/demo/exemples/DEAM-10.mp3
  python demo.py --modele .../resultats/v2/base --smiles "O=Cc1ccc(O)c(OC)c1"
  python demo.py --modele .../resultats/v2/base --id MATIERE-vanilla

Affiche c (21 familles + valence + arousal), écrit une fiche d'odeur, un SMILES et un extrait de musique.
Le texte est traduit en anglais mot à mot (bge est anglais), comme dans la démo de la v1.
"""
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F

import donnees
import modele
import musique as dec_mus
import molecule as dec_mol

p = argparse.ArgumentParser()
p.add_argument("--modele", default=f"{donnees.RACINE}/resultats/v2/base")
p.add_argument("--point", default="dernier.pt")
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--texte")
g.add_argument("--audio")
g.add_argument("--smiles")
g.add_argument("--id", help="un ID de unifie/ (sa fiche, son audio ou son SMILES selon ce qui existe)")
p.add_argument("--sortie", default="demo_v2")
p.add_argument("--duree", type=float, default=8.0)
p.add_argument("--n_fiches", type=int, default=3)
p.add_argument("--temperature", type=float, default=0.9)
p.add_argument("--graine", type=int, default=0)
args = p.parse_args()

torch.set_grad_enabled(False)
device = modele.choisir_gpu()
mod, pt = modele.charger_point(f"{args.modele}/{args.point}", device)
mg = mod.dec_musique.musicgen
FAM = pt["cfg"]["familles"]
os.makedirs(args.sortie, exist_ok=True)


def z_de_texte(t):
    t = dec_mus.traduire(t)  # mots français courants -> anglais, et préfixe « sensory: »
    return t, mod.encoder("texte", donnees.sur(donnees.lot_texte([t]), device))


def z_de_audio(chemin):
    import features
    e = donnees.lot_audio([(chemin, d) for d in features.debuts(chemin)])
    z = mod.encoder("audio", donnees.sur(e, device))
    return chemin, F.normalize(z.float().mean(0, keepdim=True), dim=-1)


def z_de_smiles(s):
    return s, mod.encoder("mol", donnees.sur(donnees.lot_molecule([s], pt["cfg"]["vocab_smiles"]), device))


if args.id:
    chemin = donnees.table_audio().get(args.id, (None, "", False))
    if chemin[0]:
        titre, z = z_de_audio(chemin[0])
    elif donnees.lire_smiles(args.id):
        titre, z = z_de_smiles(donnees.lire_smiles(args.id))
    else:
        titre, z = z_de_texte(donnees.lire_texte(args.id))
    titre = f"{args.id} ({titre[:60]})"
elif args.texte:
    titre, z = z_de_texte(args.texte)
elif args.audio:
    titre, z = z_de_audio(args.audio)
else:
    titre, z = z_de_smiles(args.smiles)

c = torch.sigmoid(mod.c(z.float()))[0].cpu().numpy()
print(f"\n=== {titre}\n")
print(f"valence {c[21]:.2f}   arousal {c[22]:.2f}")
for j in np.argsort(-c[:21])[:6]:
    print(f"  {FAM[j]:<10s} {'#' * int(round(c[j] * 30))} {c[j]:.2f}")

print("\n--- fiches d'odeur écrites depuis z")
for f in mod.dec_texte.ecrire(z, n=args.n_fiches, temperature=args.temperature):
    print(" -", f)

print("\n--- molécules écrites depuis z")
for s in mod.dec_molecule.ecrire(z[0], n=args.n_fiches, temperature=args.temperature):
    print(f" - {s}" + ("" if dec_mol.canonique(s) else "   (SMILES invalide)"))

audio = dec_mus.generer_vecteurs(mg, mod.dec_musique(z.to(mg.device)), args.duree, args.graine)
print("\n--- musique ->", dec_mus.ecrire_wav(mg, audio, f"{args.sortie}/musique.wav"))
