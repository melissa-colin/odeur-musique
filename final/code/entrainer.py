"""Entraînement du modèle (projecteurs, décodeurs, branche c) sur les vecteurs gelés.

Sur deepeirb (env odeur), depuis final/code/ :
  python entrainer.py --sortie ../../resultats/modele/drop03_p10                 # modèle final
  python entrainer.py --lam 0 --sortie ../../resultats/modele/lam0               # ablations : --lam 0 / 0.1 / 10,
  python entrainer.py --sans_va --sortie ../../resultats/modele/sans_va          # --sans_va, --sans_molecules,
                                                                                 # --dropout_mol, --patience, --graine
Écrit <sortie>/modele.pt (meilleure époque), config.json et pertes.csv.
"""
import os
import csv
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

import donnees
from modele import Modele, choisir_gpu

p = argparse.ArgumentParser()
p.add_argument("--sortie", default=f"{donnees.RACINE}/resultats/modele/drop03_p10")
p.add_argument("--lam", type=float, default=1.0, help="poids de ||z - z'||^2")
p.add_argument("--sans_va", action="store_true", help="c = 21 familles seulement")
p.add_argument("--sans_molecules", action="store_true")
p.add_argument("--dropout_mol", type=float, default=0.3)
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--patience", type=int, default=10, help="arrêt si le rappel@10 val ne monte plus")
p.add_argument("--graine", type=int, default=0)
args = p.parse_args()
BATCH = 1024  # paires musique par pas
POIDS_LEXIQUE = 0.2  # poids d'une V/A calculée par le lexique (V/A humaine : 1)

torch.manual_seed(args.graine)
np.random.seed(args.graine)
torch.set_num_threads(8)
device = choisir_gpu()

# ---------------------------------------------------------------- données (tout tient sur la carte)
D, X = donnees.charger()
modalites = ["audio", "texte"] + ([] if args.sans_molecules else ["mol"])
V = {m: torch.from_numpy(np.array(X[m])).to(device) for m in modalites}  # float16 / uint8
T = {k: torch.from_numpy(v).to(device) for k, v in D.items() if v.dtype.kind not in "OU"}
for nom in ["mus", "mol", "parf"]:
    w = np.where(D[f"{nom}_vah"], 1.0, POIDS_LEXIQUE).astype(np.float32)  # poids de chaque cible V/A
    w[np.isnan(D[f"{nom}_va"])] = 0
    T[f"{nom}_wva"] = torch.from_numpy(w).to(device)
    T[f"{nom}_va"] = torch.nan_to_num(T[f"{nom}_va"])
I = {s: {"mus": donnees.indices(D, "mus", s), "mol": donnees.indices(D, "mol", s),
         "parf": donnees.indices(D, "parf", s), "mush": donnees.indices(D, "mus", s, humaine=True)}
     for s in ["train", "val"]}
print({s: {k: len(v) for k, v in I[s].items()} for s in I})

n_c = 21 if args.sans_va else 23
mod = Modele(modalites, n_c, dropout_mol=args.dropout_mol).to(device)
opt = torch.optim.AdamW(mod.parameters(), lr=1e-3, weight_decay=1e-4)


def vec(m, lignes):
    return V[m][lignes].float()


def recon(m, sortie, cible):
    """Reconstruction d'un vecteur gelé : 1 - cosinus (CLAP, bge), BCE pour les bits de Morgan."""
    if m == "mol":
        return F.binary_cross_entropy_with_logits(sortie, cible)
    return (1 - F.cosine_similarity(sortie, cible, dim=-1)).mean()


def infonce(z1, z2):
    """InfoNCE symétrique : chaque élément doit retrouver sa paire parmi le lot."""
    logits = z1 @ z2.T * mod.log_inv_temp.exp().clamp(max=100)
    y = torch.arange(len(z1), device=z1.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def pertes(lots):
    """lots = positions dans les tables mus / mol / parf / mush. Renvoie un dict de pertes."""
    L = {k: torch.zeros((), device=device) for k in ["nce_mus", "nce_mol", "rec", "croise", "fam", "va", "ae"]}
    zs, vas, ws = [], [], []  # pour V/A et ||z - z'||

    # paires audio <-> texte de la musique, molécule <-> texte de la molécule
    paires = [("mus", "audio", "ia")] + ([("mol", "mol", "im")] if "mol" in modalites else [])
    for nom, m, col in paires:
        k = lots[nom]
        x, t = vec(m, T[f"{nom}_{col}"][k]), vec("texte", T[f"{nom}_it"][k])
        zx, zt = mod.encoder(m, x), mod.encoder("texte", t)
        L[f"nce_{nom}"] = infonce(zx, zt)
        L["rec"] = L["rec"] + recon(m, mod.decoder(m, zx), x) + recon("texte", mod.decoder("texte", zt), t)
        L["croise"] = L["croise"] + recon("texte", mod.decoder("texte", zx), t) + recon(m, mod.decoder(m, zt), x)
        zs += [zx, zt]
        vas += [T[f"{nom}_va"][k]] * 2
        ws += [T[f"{nom}_wva"][k]] * 2

    # parfums : supervision des 21 familles (BCE multi-label) + reconstruction du texte
    k = lots["parf"]
    t = vec("texte", T["parf_it"][k])
    zp = mod.encoder("texte", t)
    L["rec"] = L["rec"] + recon("texte", mod.decoder("texte", zp), t)
    L["fam"] = F.binary_cross_entropy_with_logits(mod.c(zp)[:, :21], T["parf_fam"][k])
    zs.append(zp)
    vas.append(T["parf_va"][k])
    ws.append(T["parf_wva"][k])

    # musiques à V/A humaine : un petit lot en plus à chaque pas (sinon ~1,5 % du lot)
    k = lots["mush"]
    zs.append(torch.cat([mod.encoder("audio", vec("audio", T["mus_ia"][k])),
                         mod.encoder("texte", vec("texte", T["mus_it"][k]))]))
    vas.append(T["mus_va"][k].repeat(2, 1))
    ws.append(T["mus_wva"][k].repeat(2, 1))

    z = torch.cat(zs)
    c = mod.c(z)
    if n_c == 23:
        va, w = torch.cat(vas), torch.cat(ws)
        L["va"] = (w * (torch.sigmoid(c[:, 21:]) - va) ** 2).sum() / w.sum().clamp(min=1)
    L["ae"] = ((z - mod.z_prime(c)) ** 2).sum(-1).mean()
    L["total"] = L["nce_mus"] + L["nce_mol"] + L["rec"] + L["croise"] + L["fam"] + L["va"] + args.lam * L["ae"]
    return L


RNG = np.random.default_rng(args.graine)


def tirer(s, rng=RNG):
    """Lot des petites tables (sans remise dans le lot). Les paires musique suivent une permutation par époque."""
    tailles = {"mol": BATCH // 4, "parf": BATCH // 2, "mush": BATCH // 4}
    return {k: torch.from_numpy(rng.choice(I[s][k], size=min(n, len(I[s][k])), replace=False)).to(device)
            for k, n in tailles.items()}


# val : paires musique dans un ordre aléatoire fixe (des tranches de la liste triée par ID donneraient
# des lots d'une seule source, plus durs que ceux du train)
VAL_MUS = np.random.default_rng(0).permutation(I["val"]["mus"])
VAL_1000 = VAL_MUS[:1000]  # sous-ensemble fixe pour le rappel@10 (critère d'arrêt)


def evaluer_val(n_lots=10):
    """Pertes val moyennes sur des lots fixes + rappel@10 audio -> texte parmi 1000 paires val."""
    mod.eval()
    tot = {}
    n_lots = min(n_lots, max(1, len(VAL_MUS) // BATCH))
    with torch.no_grad():
        for b in range(n_lots):
            lots = tirer("val", np.random.default_rng(b))
            lots["mus"] = torch.from_numpy(VAL_MUS[b * BATCH:(b + 1) * BATCH]).to(device)
            for k, v in pertes(lots).items():
                tot[k] = tot.get(k, 0) + v.item() / n_lots
        k = torch.from_numpy(VAL_1000).to(device)
        S = mod.encoder("audio", vec("audio", T["mus_ia"][k])) @ mod.encoder("texte", vec("texte", T["mus_it"][k])).T
        rang = (S > S.diag()[:, None]).sum(1)  # 0 = le bon texte est classé premier
        tot["rappel10"] = (rang < 10).float().mean().item()
    mod.train()
    return tot


# ---------------------------------------------------------------- boucle
os.makedirs(args.sortie, exist_ok=True)
cfg = vars(args) | {"modalites": modalites, "n_c": n_c, "familles": donnees.ACCORDS}
journal = open(f"{args.sortie}/pertes.csv", "w", newline="")
ecr = None
meilleure, attente = -1, 0
for ep in range(1, args.epochs + 1):
    t0 = time.time()
    perm = RNG.permutation(I["train"]["mus"])
    n_pas = len(perm) // BATCH
    somme = {}
    for b in range(n_pas):
        lots = tirer("train")
        lots["mus"] = torch.from_numpy(perm[b * BATCH:(b + 1) * BATCH]).to(device)
        L = pertes(lots)
        opt.zero_grad()
        L["total"].backward()
        opt.step()
        for k, v in L.items():
            somme[k] = somme.get(k, 0) + v.item() / n_pas
    val = evaluer_val()
    ligne = {"epoque": ep, "secondes": round(time.time() - t0, 1), "temperature": round(1 / mod.log_inv_temp.exp().item(), 4)}
    ligne |= {f"train_{k}": round(v, 5) for k, v in somme.items()} | {f"val_{k}": round(v, 5) for k, v in val.items()}
    if ecr is None:
        ecr = csv.DictWriter(journal, fieldnames=list(ligne))
        ecr.writeheader()
    ecr.writerow(ligne)
    journal.flush()
    print(f"époque {ep} ({ligne['secondes']} s) : train {somme['total']:.4f}  val {val['total']:.4f}  "
          + " ".join(f"{k}={val[k]:.3f}" for k in ["nce_mus", "nce_mol", "fam", "va", "ae", "rappel10"]))
    if val["rappel10"] > meilleure:  # on garde la meilleure époque
        meilleure, attente = val["rappel10"], 0
        torch.save(mod.state_dict(), f"{args.sortie}/modele.pt")
        cfg["meilleure_epoque"], cfg["meilleure_rappel10_val"] = ep, round(val["rappel10"], 4)
        json.dump(cfg, open(f"{args.sortie}/config.json", "w"), indent=1, ensure_ascii=False)
    else:
        attente += 1
        if attente >= args.patience:
            print("arrêt (patience)")
            break
print("meilleure époque", cfg["meilleure_epoque"], "->", args.sortie)
