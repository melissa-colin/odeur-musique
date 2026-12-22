"""Démo : un fichier audio -> c (familles relatives à la musique moyenne + valence/arousal) et les odeurs les plus proches.

Sur le PC (CPU ou petit GPU), depuis projet/code/modele/ :
  conda run -n dev python demo.py ma_musique.mp3
  conda run -n dev python demo.py ma_musique.mp3 -k 8 --modele ../../modele_final --vecteurs ../../demo/vecteurs_odeurs.npz
Besoins : torch, transformers, numpy, pandas, ffmpeg (CLAP laion/larger_clap_general, constante MODELE de
code/features/audio_clap.py, est téléchargé au 1er lancement).
CLAP est calculé comme pour l'éval (code/features/audio_clap.py) : jusqu'à 6 extraits de 10 s, moyenne, normalisé.
"""
import os
import sys
import math
import argparse
import subprocess
import numpy as np
import torch

from modele import charger_modele

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ICI}/../features")
from audio_clap import MODELE, SR, DUREE, decode  # même CLAP et même décodage que l'étape 1


def clap_audio(chemin, device):
    from transformers import ClapFeatureExtractor, ClapModel
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", chemin],
                         capture_output=True, text=True).stdout
    d = float(out) if out.strip() else DUREE
    debuts = np.linspace(0, max(0.0, d - DUREE), min(6, max(1, math.ceil(d / DUREE))))
    fe = ClapFeatureExtractor.from_pretrained(MODELE)
    clap = ClapModel.from_pretrained(MODELE).to(device).eval()
    vecs = []
    for deb in debuts:
        x = decode(chemin, float(deb))
        if len(x) < SR // 2:
            continue
        inp = fe(x, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            e = clap.get_audio_features(input_features=inp["input_features"].to(device), is_longer=inp["is_longer"].to(device))
            if not torch.is_tensor(e):  # transformers v5
                e = e.pooler_output
        vecs.append(torch.nn.functional.normalize(e.float(), dim=-1)[0])
    assert vecs, "audio illisible"
    return torch.nn.functional.normalize(torch.stack(vecs).mean(0), dim=-1)


p = argparse.ArgumentParser()
p.add_argument("audio")
p.add_argument("-k", type=int, default=5)
p.add_argument("--modele", default=f"{ICI}/../../modele_final")
p.add_argument("--vecteurs", default=f"{ICI}/../../demo/vecteurs_odeurs.npz")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
mod, cfg = charger_modele(args.modele, device)
V = np.load(args.vecteurs)

with torch.no_grad():
    z = mod.encoder("audio", clap_audio(args.audio, device)[None])[0]
    logits = mod.c(z[None])[0].cpu().numpy()
    c = 1 / (1 + np.exp(-logits))
fam = cfg["familles"]
# familles relatives à la musique moyenne : z-score des logits (calibration sur 5000 musiques du test),
# car la branche familles n'a vu que des parfums et sigmoïde(c) est haute pour presque toutes les musiques
cal = np.load(f"{args.modele}/calibration_c.npz")
zs = (logits - cal["moyenne"]) / cal["ecart_type"]
print(f"\n=== {args.audio}\n\nfamilles (par rapport à la musique moyenne, en écarts-types) :")
for i in np.argsort(-zs[:21])[:6]:
    print(f"  {fam[i]:<10s} {zs[i]:+.1f}  " + "#" * int(round(4 * max(zs[i], 0))))
if cfg["n_c"] == 23:
    print(f"  valence {c[21]:.2f}   arousal {c[22]:.2f}   (0 = négatif / calme, 1 = positif / énergique)")

zc = torch.nn.functional.normalize(z.cpu() - torch.from_numpy(V["moy_audio"]), dim=-1).numpy()
sim = V["z"].astype(np.float32) @ zc
for typ, titre in [("parfum", "parfums"), ("molecule", "molécules"), ("matiere", "matières premières"), ("odeur", "odeurs nommées")]:
    r = np.where(V["types"] == typ)[0]
    if not len(r):
        continue
    print(f"\n{titre} les plus proches (z) :")
    for j in r[np.argsort(-sim[r])[:args.k]]:
        print(f"  {sim[j]:+.2f}  {V['ids'][j]}  {V['noms'][j][:110]}")
