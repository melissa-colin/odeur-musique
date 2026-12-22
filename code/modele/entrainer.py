"""Entraînement du modèle (projecteurs, décodeurs, branche c) sur les vecteurs gelés.

Exemple (sur deepeirb) :
  nice -n 19 /data1/mcolin006/conda/bin/conda run -n odeur python entrainer.py --sortie ../../resultats/modele/base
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
p.add_argument("--sortie", default=f"{donnees.RACINE}/resultats/modele/base")
p.add_argument("--lam", type=float, default=1.0, help="poids de ||z - z'||^2")
p.add_argument("--sans_va", action="store_true", help="c = 21 familles seulement")
p.add_argument("--sans_molecules", action="store_true")
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--patience", type=int, default=5, help="early stopping sur le rappel@10 val")
p.add_argument("--part_jmc", type=float, default=0, help="part max de JamendoMaxCaps dans les paires musique (0 = pas de plafond)")
p.add_argument("--batch", type=int, default=1024, help="paires musique par pas")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--poids_lexique", type=float, default=0.2, help="poids d'une V/A lexique (humaine = 1)")
p.add_argument("--pas_max", type=int, default=0, help="limite de pas par époque (tests rapides)")
p.add_argument("--wd", type=float, default=1e-4, help="weight decay (AdamW)")
p.add_argument("--dropout_mol", type=float, default=0.1, help="dropout du projecteur molécule (couche cachée et, si ≠ 0,1, bits de Morgan en entrée)")
p.add_argument("--n_mol", type=int, default=256, help="paires molécule par pas (train ; le val garde 256)")
p.add_argument("--graine", type=int, default=0)
p.add_argument("--pseudo_paires", help="paires.npz de pseudo_paires.py : perte contrastive audio(musique) <-> texte(odeur)")
p.add_argument("--lam_po", type=float, default=0.0, help="poids de la perte sur les pseudo-paires")
p.add_argument("--depuis", help="modele.pt de départ (réglage fin)")
p.add_argument("--paires_reelles", help="pli_k.npz de code/pubs/tester.py : vraies paires chanson de pub (CLAP) <-> parfum (texte)")
p.add_argument("--lam_reel", type=float, default=0.0, help="poids de la perte sur les vraies paires (toutes à chaque pas)")
args = p.parse_args()

torch.manual_seed(args.graine)
np.random.seed(args.graine)
torch.set_num_threads(8)
device = choisir_gpu()
print("device :", device, os.environ.get("CUDA_VISIBLE_DEVICES", ""))

# ---------------------------------------------------------------- données (tout tient sur la carte)
D, X = donnees.charger()
modalites = ["audio", "texte"] + ([] if args.sans_molecules or "mol" not in X else ["mol"])
V = {m: torch.from_numpy(np.array(X[m])).to(device) for m in modalites}  # float16 / uint8
T = {k: torch.from_numpy(v).to(device) for k, v in D.items() if v.dtype != object and v.dtype.kind != "U"}
for nom in ["mus", "mol", "parf"]:
    T[f"{nom}_wva"] = torch.from_numpy(donnees.poids_va(D, nom, args.poids_lexique)).to(device)
    T[f"{nom}_va"] = torch.nan_to_num(T[f"{nom}_va"])
I = {s: {"mus": donnees.indices(D, "mus", s), "mol": donnees.indices(D, "mol", s),
         "parf": donnees.indices(D, "parf", s), "mush": donnees.indices(D, "mus", s, humaine=True)}
     for s in ["train", "val"]}
for s in I:
    print(s, {k: len(v) for k, v in I[s].items()})

n_c = 21 if args.sans_va else 23
mod = Modele(modalites, n_c, dropout_mol=args.dropout_mol).to(device)
if args.depuis:
    mod.load_state_dict(torch.load(args.depuis, map_location=device))
# pseudo-paires musique -> odeur : position dans la table mus, ligne de texte_bge de l'odeur, poids de confiance
PO = {}
if args.pseudo_paires:
    pp = np.load(args.pseudo_paires)
    for s in ["train", "val"]:
        PO[s] = {k: torch.from_numpy(pp[f"{s}_{k}"].astype(np.float32 if k == "w" else np.int64)).to(device)
                 for k in ["mus", "od", "w"]}
        I[s]["po"] = np.arange(len(pp[f"{s}_mus"]))
    print("pseudo-paires :", {s: len(I[s]["po"]) for s in PO})
PR = {}  # vraies paires des pubs : CLAP de la chanson (pas dans features/), ligne texte_bge du parfum
if args.paires_reelles:
    pr = np.load(args.paires_reelles)
    # texte_ligne (ligne de texte_bge, pubs) ou texte (vecteur bge donné directement, ex. arômes de Mesz)
    PR = {k: torch.from_numpy(pr[k]).to(device) for k in ["clap", "texte_ligne", "texte", "parfum", "chanson"] if k in pr.files}
    print("vraies paires :", len(pr["clap"]))
opt = torch.optim.AdamW(mod.parameters(), lr=args.lr, weight_decay=args.wd)
print("paramètres :", sum(p.numel() for p in mod.parameters()))


def vec(m, lignes):
    return V[m][lignes].float()


def recon(m, sortie, cible):
    """Reconstruction d'un vecteur gelé : 1 - cosinus (CLAP, bge), BCE pour les bits de Morgan."""
    if m == "mol":
        return F.binary_cross_entropy_with_logits(sortie, cible)
    return (1 - F.cosine_similarity(sortie, cible, dim=-1)).mean()


def infonce(z1, z2, w=None, masque=None):
    """InfoNCE symétrique : chaque élément doit retrouver sa paire parmi le lot.
    w : poids de chaque paire ; masque : faux négatifs à ignorer (même musique ou même odeur ailleurs dans le lot)."""
    logits = z1 @ z2.T * mod.log_inv_temp.exp().clamp(max=100)
    if masque is not None:
        logits = logits.masked_fill(masque, float("-inf"))
    y = torch.arange(len(z1), device=z1.device)
    if w is None:
        return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
    ce = F.cross_entropy(logits, y, reduction="none") + F.cross_entropy(logits.T, y, reduction="none")
    return (w * ce).sum() / w.sum() / 2


def pertes(lots, s="train"):
    """lots = positions dans les tables mus / mol / parf / mush (/ po). Renvoie un dict de pertes."""
    L = {k: torch.zeros((), device=device) for k in ["nce_mus", "nce_mol", "rec", "croise", "fam", "va", "ae", "po", "reel"]}
    if PR and s == "train":  # vraies paires : toutes à chaque pas (moins de 100), faux négatifs masqués
        za = mod.encoder("audio", PR["clap"].float())
        zo = mod.encoder("texte", PR["texte"].float() if "texte" in PR else vec("texte", PR["texte_ligne"]))
        m, o = PR["chanson"], PR["parfum"]
        masque = ((m[:, None] == m[None]) | (o[:, None] == o[None])) & ~torch.eye(len(m), dtype=torch.bool, device=device)
        L["reel"] = infonce(za, zo, masque=masque)
    if "po" in lots:  # pseudo-paires : audio de la musique <-> texte de l'odeur, pondérées par la confiance
        m, o = PO[s]["mus"][lots["po"]], PO[s]["od"][lots["po"]]
        za = mod.encoder("audio", vec("audio", T["mus_ia"][m]))
        zo = mod.encoder("texte", vec("texte", o))
        masque = ((m[:, None] == m[None]) | (o[:, None] == o[None])) & ~torch.eye(len(m), dtype=torch.bool, device=device)
        L["po"] = infonce(za, zo, PO[s]["w"][lots["po"]], masque)
    zs, cs, vas, ws = [], [], [], []  # pour V/A et ||z - z'||

    paires = [("mus", "audio", "ia")]
    if "mol" in modalites:
        paires.append(("mol", "mol", "im"))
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
    zh = torch.cat([mod.encoder("audio", vec("audio", T["mus_ia"][k])),
                    mod.encoder("texte", vec("texte", T["mus_it"][k]))])
    zs.append(zh)
    vas.append(T["mus_va"][k].repeat(2, 1))
    ws.append(T["mus_wva"][k].repeat(2, 1))

    z = torch.cat(zs)
    c = mod.c(z)
    if n_c == 23:
        va, w = torch.cat(vas), torch.cat(ws)
        L["va"] = (w * (torch.sigmoid(c[:, 21:]) - va) ** 2).sum() / w.sum().clamp(min=1)
    L["ae"] = ((z - mod.z_prime(c)) ** 2).sum(-1).mean()
    L["total"] = L["nce_mus"] + L["nce_mol"] + L["rec"] + L["croise"] + L["fam"] + L["va"] + args.lam * L["ae"] + args.lam_po * L["po"] + args.lam_reel * L["reel"]
    return L


RNG = np.random.default_rng(args.graine)


def tirer(s, B, rng=RNG):
    """Un lot (sans remise dans le lot) pour les petites tables ; la musique suit une permutation (voir la boucle)."""
    tailles = {"mol": args.n_mol if s == "train" else B // 4, "parf": B // 2, "mush": B // 4}
    if PO:
        tailles["po"] = B // 2
    return {k: torch.from_numpy(rng.choice(I[s][k], size=min(n, len(I[s][k])), replace=False)).to(device)
            for k, n in tailles.items()}


# val : paires musique dans un ordre aléatoire FIXE. (v1 : tranches contiguës de la liste triée par ID,
# donc des lots d'une seule source, plus durs que les lots du train ; la perte n'était pas comparable.)
VAL_MUS = np.random.default_rng(0).permutation(I["val"]["mus"])
VAL_1000 = VAL_MUS[:1000]  # sous-ensemble fixe pour le rappel@10 (critère d'arrêt)
if PO:  # 1000 pseudo-paires val fixes, une seule fois chaque musique et chaque odeur
    _m, _o = PO["val"]["mus"].cpu().numpy(), PO["val"]["od"].cpu().numpy()
    _q = np.random.default_rng(0).permutation(len(_m))
    _q = _q[np.unique(_m[_q], return_index=True)[1]]
    _q = _q[np.unique(_o[_q], return_index=True)[1]]
    VAL_PO = torch.from_numpy(np.random.default_rng(1).permutation(_q)[:1000]).to(device)


def evaluer_val(n_lots=10):
    """Pertes val moyennes sur des lots fixes (mêmes lots à chaque époque) + rappel@10 audio -> texte."""
    mod.eval()
    tot = {}
    n_lots = min(n_lots, max(1, len(VAL_MUS) // args.batch))
    with torch.no_grad():
        for b in range(n_lots):
            lots = tirer("val", args.batch, np.random.default_rng(b))
            lots["mus"] = torch.from_numpy(VAL_MUS[b * args.batch:(b + 1) * args.batch]).to(device)
            for k, v in pertes(lots, "val").items():
                tot[k] = tot.get(k, 0) + v.item() / n_lots
        k = torch.from_numpy(VAL_1000).to(device)
        za = mod.encoder("audio", vec("audio", T["mus_ia"][k]))
        zt = mod.encoder("texte", vec("texte", T["mus_it"][k]))
        S = za @ zt.T
        rang = (S > S.diag()[:, None]).sum(1)  # 0 = le bon texte est classé premier parmi les 1000
        tot["rappel10"] = (rang < 10).float().mean().item()
        if PO:  # même chose sur 1000 pseudo-paires val (musiques et odeurs toutes différentes)
            za = mod.encoder("audio", vec("audio", T["mus_ia"][PO["val"]["mus"][VAL_PO]]))
            zo = mod.encoder("texte", vec("texte", PO["val"]["od"][VAL_PO]))
            S = za @ zo.T
            tot["po_rappel10"] = ((S > S.diag()[:, None]).sum(1) < 10).float().mean().item()
    mod.train()
    return tot


JMC = np.char.startswith(D["mus_id"][I["train"]["mus"]], "JMC-")


def ordre_epoque():
    """Paires musique de l'époque. Avec --part_jmc p : toutes les paires hors JMC + un tirage de JMC
    tel que JMC fasse au plus p des paires (nouveau tirage à chaque époque)."""
    tr = I["train"]["mus"]
    if not args.part_jmc:
        return RNG.permutation(tr)
    autres, jmc = tr[~JMC], tr[JMC]
    n = min(len(jmc), int(len(autres) * args.part_jmc / (1 - args.part_jmc)))
    return RNG.permutation(np.concatenate([autres, RNG.choice(jmc, n, replace=False)]))


# ---------------------------------------------------------------- boucle
os.makedirs(args.sortie, exist_ok=True)
cfg = vars(args) | {"modalites": modalites, "n_c": n_c, "familles": donnees.ACCORDS}
journal = open(f"{args.sortie}/pertes.csv", "w", newline="")
ecr = None
meilleure, attente = -1, 0
if args.depuis:
    print("époque 0 (modèle de départ) :", {k: round(v, 3) for k, v in evaluer_val().items()})
for ep in range(1, args.epochs + 1):
    t0 = time.time()
    perm = ordre_epoque()
    n_pas = len(perm) // args.batch
    if args.pas_max:
        n_pas = min(n_pas, args.pas_max)
    somme = {}
    for b in range(n_pas):
        lots = tirer("train", args.batch)
        lots["mus"] = torch.from_numpy(perm[b * args.batch:(b + 1) * args.batch]).to(device)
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
          + " ".join(f"{k}={val[k]:.3f}" for k in ["nce_mus", "nce_mol", "rec", "croise", "fam", "va", "ae", "po", "rappel10", "po_rappel10"] if k in val))
    # critère d'arrêt : rappel@10 audio -> texte sur 1000 paires val fixes (+ celui des pseudo-paires val s'il y en a)
    critere = val["rappel10"] + val.get("po_rappel10", 0)
    if critere > meilleure:
        meilleure, attente = critere, 0
        torch.save(mod.state_dict(), f"{args.sortie}/modele.pt")
        cfg["meilleure_epoque"], cfg["meilleure_rappel10_val"] = ep, round(val["rappel10"], 4)
        cfg["meilleure_po_rappel10_val"] = round(val.get("po_rappel10", 0), 4)
        json.dump(cfg, open(f"{args.sortie}/config.json", "w"), indent=1, ensure_ascii=False)
    else:
        attente += 1
        if attente >= args.patience:
            print("early stopping")
            break
print("fini ; meilleure époque", cfg["meilleure_epoque"], "->", args.sortie)
