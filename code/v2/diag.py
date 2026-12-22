"""Diagnostic des « nan » : charge un lot et dit où ça casse. Sur deepeirb, depuis code/v2/ :
  nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u diag.py
"""
import sys
import torch
import numpy as np

import donnees
import modele

dev = "cuda" if torch.cuda.is_available() else "cpu"
D = donnees.tables()
vocab = donnees.vocabulaire_smiles(D)
lots = donnees.Lots(D, "train", vocab, n_mus=4, n_mol=4, n_parf=4, n_mush=2)
b = lots[0]

print("\n=== tailles du lot")
for k in ["mus", "mus_txt", "mol", "mol_txt", "parf_txt"]:
    e = b[k]
    n = len(e["ids"]) if "ids" in e else (len(e["mels"]) if "mels" in e else e.get("n"))
    print(f"  {k:9s} n={n}")
print(f"  parf_fam {np.shape(b['parf_fam'])}")

print("\n=== textes et fiches (longueur des jetons)")
for k in ["mus_txt", "mol_txt", "parf_txt"]:
    f = b[k]["fiches"]
    m = b[k]["masque"]
    print(f"  {k:9s} fiches={[len(j) for j in f]}  masque_somme={m.sum(1).tolist()}")

print("\n=== molécules")
print(f"  atomes={tuple(b['mol']['atomes'].shape)} aretes={tuple(b['mol']['aretes'].shape)} "
      f"lot={b['mol']['lot'].tolist()} n={b['mol']['n']}")
print(f"  smiles codés : {[len(s) for s in b['mol']['smiles']]}")

cfg = {"vocab_smiles": len(vocab), "n_c": 23, "couches": 4, "k_prefixe": 8, "L_musique": 8, "lm": "distilgpt2"}
mod = modele.construire(cfg, device=dev, device_musicgen=dev).eval()


def verif(nom, t):
    t = t.detach().float()
    mauvais = (~torch.isfinite(t)).any(-1)
    print(f"  {nom:10s} {tuple(t.shape)}  lignes non finies : {mauvais.sum().item()}/{len(t)}"
          + (f"  -> indices {torch.nonzero(mauvais).flatten().tolist()}" if mauvais.any() else "  ok"))
    return t


print("\n=== sorties des encodeurs (float32, sans autocast)")
with torch.no_grad():
    for m, k in [("audio", "mus"), ("texte", "mus_txt"), ("texte", "mol_txt"),
                 ("texte", "parf_txt"), ("mol", "mol")]:
        e = {kk: (vv.to(dev) if torch.is_tensor(vv) else vv) for kk, vv in b[k].items()}
        verif(f"{m}/{k}", mod.brut(m, e))
        verif(f"  -> z", mod.encoder(m, e))

print("\n=== pareil sous autocast bfloat16")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev != "cpu")):
    for m, k in [("audio", "mus"), ("texte", "mus_txt"), ("texte", "parf_txt"), ("mol", "mol")]:
        e = {kk: (vv.to(dev) if torch.is_tensor(vv) else vv) for kk, vv in b[k].items()}
        verif(f"{m}/{k}", mod.brut(m, e))

print("\n=== poids du modèle")
for n, p in mod.named_parameters():
    if not torch.isfinite(p).all():
        print(f"  NON FINI : {n}")
print("  (rien au-dessus = tous les poids sont finis)")
