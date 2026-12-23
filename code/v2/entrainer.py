"""Entraînement conjoint de la v2 : un seul entraînement pour tous les objectifs.

  reconstruction propre : audio -> ses jetons EnCodec, texte -> ses jetons, molécule -> son SMILES
  croisé               : texte de la musique -> l'audio, audio -> le texte, texte -> le SMILES, molécule -> le texte
  contrastive          : InfoNCE symétrique sur les vraies paires (audio/texte, molécule/texte)
  étiquettes           : familles Parfumo (BCE) et valence/arousal (MSE pondérée) par la branche c
  lambda * ||z - z'||^2

Poids : tout à 1, sauf lambda (--lam) et le croisé, qui monte de 0 à 1 pendant les --echauffement premiers pas.
C'est l'ordre demandé : on fait d'abord converger ce qui se montre le plus tôt (chaque modalité se reconstruit
elle-même), puis le croisé, le reste pesant pareil du début à la fin.

Reprise obligatoire (l'entraînement dure des jours) : `dernier.pt` contient le modèle, l'optimiseur, l'époque et
le pas. Relancer la même commande reprend où on en était. Les points sont écrits par renommage atomique, donc
evaluer.py peut lire `dernier.pt` pendant que ça tourne.

  python entrainer.py --sortie .../resultats/v2/base
  python entrainer.py --sortie .../resultats/v2/base --gpu_musicgen 1    # MusicGen sur la 2e carte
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
import modele

p = argparse.ArgumentParser()
p.add_argument("--sortie", default=f"{donnees.RACINE}/resultats/v2/base")
p.add_argument("--lam", type=float, default=1.0, help="poids de ||z - z'||^2")
p.add_argument("--poids_gen", type=float, default=1.0, help="poids des pertes de génération")
p.add_argument("--echauffement", type=int, default=2000, help="pas avant que le croisé pèse 1")
p.add_argument("--n_mus", type=int, default=24)
p.add_argument("--n_mol", type=int, default=8)
p.add_argument("--n_parf", type=int, default=16)
p.add_argument("--n_mush", type=int, default=8, help="musiques à V/A humaine ajoutées au lot musique")
p.add_argument("--t_max", type=int, default=500, help="jetons EnCodec par musique (500 = 10 s)")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--lr_encodeurs", type=float, default=2e-5, help="CLAP et bge : plus bas, ils sont pré-entraînés")
p.add_argument("--epoques", type=int, default=3)
p.add_argument("--processus", type=int, default=8, help="processus du DataLoader (ffmpeg, mel, tokenisation)")
p.add_argument("--gpu_musicgen", type=int, default=-1, help="carte de MusicGen (-1 = la même que le reste)")
p.add_argument("--minutes", type=float, default=20, help="minutes entre deux points de sauvegarde")
p.add_argument("--trace", type=int, default=50, help="écrire une ligne de pertes tous les N pas")
p.add_argument("--pas_max", type=int, default=0, help="s'arrêter après N pas (essais locaux)")
p.add_argument("--couches", type=int, default=4, help="blocs du tronc commun")
p.add_argument("--graine", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.graine)
np.random.seed(args.graine)
torch.set_num_threads(8)
os.makedirs(args.sortie, exist_ok=True)
device = modele.choisir_gpu()
dev_mg = f"cuda:{args.gpu_musicgen}" if args.gpu_musicgen >= 0 and torch.cuda.is_available() else device

# ---------------------------------------------------------------- données et modèle
D = donnees.tables()
vocab = donnees.vocabulaire_smiles(D)
cfg = vars(args) | {"n_c": 23, "k_prefixe": 8, "L_musique": 8, "lm": "distilgpt2",
                    "vocab_smiles": vocab, "familles": donnees.ACCORDS}
print(f"device {device}, MusicGen sur {dev_mg}, vocabulaire SMILES {len(vocab)} caractères", flush=True)

mod = modele.construire(cfg, device, dev_mg)
mg = mod.dec_musique.musicgen
params = mod.parametres()
noms_encodeurs = ("clap.", "bge.", "dec_texte.lm.")  # tout ce qui est pré-entraîné apprend plus lentement
groupes = [{"params": [p_ for n, p_ in mod.named_parameters()
                       if p_.requires_grad and n.startswith(noms_encodeurs)], "lr": args.lr_encodeurs},
           {"params": [p_ for n, p_ in mod.named_parameters()
                       if p_.requires_grad and not n.startswith(noms_encodeurs)], "lr": args.lr},
           {"params": [p_ for p_ in mg.parameters() if p_.requires_grad], "lr": args.lr_encodeurs}]
opt = torch.optim.AdamW(groupes, lr=args.lr, weight_decay=0.01)
print(f"{sum(p_.numel() for p_ in params) / 1e6:.1f} M paramètres entraînés sur "
      f"{(sum(p_.numel() for p_ in mod.parameters()) + sum(p_.numel() for p_ in mg.parameters())) / 1e6:.1f} M",
      flush=True)

# ---------------------------------------------------------------- reprise
etat = {"epoque": 1, "pas": 0, "pas_total": 0}
if os.path.exists(f"{args.sortie}/dernier.pt"):
    pt = torch.load(f"{args.sortie}/dernier.pt", map_location="cpu", weights_only=False)
    # un point abîmé par un nan repartirait en nan dès le premier pas, sans rien dire : on refuse de le charger
    casses = [n for n, t in pt["etat"].items() if not torch.isfinite(t).all()]
    if casses:
        print(f"dernier.pt contient {len(casses)} tenseurs non finis sur {len(pt['etat'])} : on s'arrête plutôt "
              f"que de reprendre dessus. Renommez le dossier de sortie pour repartir de zéro.", flush=True)
        exit(3)  # code distinct : lance.sh ne doit pas relancer en boucle sur un point qui restera abîmé
    mod.charger_etat(pt["etat"])
    # si le code a changé entre deux lancements, les groupes de l'optimiseur peuvent ne plus correspondre :
    # on préfère repartir avec un optimiseur neuf plutôt que de perdre des jours d'entraînement
    memes = [len(a["params"]) for a in pt["opt"]["param_groups"]] == [len(b["params"]) for b in opt.param_groups]
    if memes:
        opt.load_state_dict(pt["opt"])
    else:
        print("état de l'optimiseur incompatible : on repart avec un optimiseur neuf", flush=True)
    etat = {k: pt[k] for k in ["epoque", "pas", "pas_total"]}
    print(f"reprise : époque {etat['epoque']}, pas {etat['pas']} ({etat['pas_total']} pas en tout)", flush=True)
json.dump({k: v for k, v in cfg.items() if k != "vocab_smiles"} | {"n_vocab_smiles": len(vocab)},
          open(f"{args.sortie}/config.json", "w"), indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- les pertes d'un pas

def va_de(b, nom, z_list):
    va, w = donnees.poids_va(b[f"{nom}_va"], b[f"{nom}_vah"])
    return (torch.from_numpy(va).to(device).repeat(len(z_list), 1),
            torch.from_numpy(w).to(device).repeat(len(z_list), 1))


def pertes(b, poids_croise):
    L = {}
    z_a = mod.encoder("audio", b["mus"])                 # audio des musiques
    z_tm = mod.encoder("texte", b["mus_txt"])            # texte des musiques
    z_m = mod.encoder("mol", b["mol"])                   # graphe des molécules
    z_tl = mod.encoder("texte", b["mol_txt"])            # texte des molécules
    z_p = mod.encoder("texte", b["parf_txt"])            # fiches de parfums

    codes = modele.codes_encodec(mg, modele.vers(b["mus"]["y32"], dev_mg))[:, :args.t_max]
    L["nce_mus"] = modele.infonce(z_a, z_tm, mod.log_inv_temp)
    L["nce_mol"] = modele.infonce(z_m, z_tl, mod.log_inv_temp)

    # 1. chaque modalité se reconstruit elle-même
    L["rec_mus"] = mod.dec_musique.perte_musicgen(modele.vers(z_a, dev_mg), codes)
    L["rec_txt"] = (mod.dec_texte.perte_texte(z_tm, b["mus_txt"]["fiches"])
                    + mod.dec_texte.perte_texte(z_tl, b["mol_txt"]["fiches"])
                    + mod.dec_texte.perte_texte(z_p, b["parf_txt"]["fiches"])) / 3
    L["rec_mol"] = mod.dec_molecule.perte_smiles(z_m, b["mol"]["smiles"])

    # 2. croisé, sur les vraies paires seulement
    L["croise"] = (modele.vers(mod.dec_musique.perte_musicgen(modele.vers(z_tm, dev_mg), codes), device)
                   + mod.dec_texte.perte_texte(z_a, b["mus_txt"]["fiches"])
                   + mod.dec_molecule.perte_smiles(z_tl, b["mol"]["smiles"])
                   + mod.dec_texte.perte_texte(z_m, b["mol_txt"]["fiches"])) / 4

    # 3. étiquettes : familles sur les parfums, V/A sur tout ce qui en a une
    L["fam"] = F.binary_cross_entropy_with_logits(mod.c(z_p)[:, :21],
                                                  torch.from_numpy(b["parf_fam"]).to(device))
    z = torch.cat([z_a, z_tm, z_m, z_tl, z_p])
    va, w = zip(*[va_de(b, "mus", [z_a, z_tm]), va_de(b, "mol", [z_m, z_tl]), va_de(b, "parf", [z_p])])
    va, w = torch.cat(va), torch.cat(w)
    c = mod.c(z)
    L["va"] = (w * (torch.sigmoid(c[:, 21:]) - va) ** 2).sum() / w.sum().clamp(min=1)
    L["ae"] = ((z - mod.z_prime(c)) ** 2).sum(-1).mean()

    L["total"] = (L["nce_mus"] + L["nce_mol"] + L["fam"] + L["va"] + args.lam * L["ae"]
                  + args.poids_gen * (modele.vers(L["rec_mus"], device) + L["rec_txt"] + L["rec_mol"]))
    if poids_croise:  # au tout premier pas le poids vaut 0 : on n'ajoute rien, 0 * inf ferait un nan
        L["total"] = L["total"] + args.poids_gen * poids_croise * L["croise"]
    return L


# ---------------------------------------------------------------- boucle

def point(nom, avec_opt=True):
    pt = {"cfg": cfg, "etat": mod.etat(), "epoque": etat["epoque"], "pas": etat["pas"],
          "pas_total": etat["pas_total"], "args": vars(args)}
    if avec_opt:
        pt["opt"] = opt.state_dict()
    modele.sauver_point(f"{args.sortie}/{nom}", pt)


def normes_gradient():
    """Norme du gradient par branche, avant écrêtage. Utile à deux titres : si une seule branche domine, un
    écrêtage global à 1 la privilégie et les autres n'apprennent presque plus ; et une branche dont la norme
    s'emballe est celle qui débordera un jour en bfloat16."""
    c = {}
    for n, p_ in list(mod.named_parameters()) + [("musicgen." + n, q) for n, q in mg.named_parameters()]:
        if p_.grad is not None:
            b = ".".join(n.split(".")[:2]) if n.startswith(("clap.", "bge.", "dec_", "musicgen.")) else n.split(".")[0]
            c[b] = c.get(b, 0.0) + float(p_.grad.detach().float().pow(2).sum())
    return {f"n_{k}": round(v ** 0.5, 2) for k, v in sorted(c.items())}


def ligne_csv(chemin, ligne):
    neuf = not os.path.exists(chemin)
    with open(chemin, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ligne))
        if neuf:
            w.writeheader()
        w.writerow(ligne)


mod.train()
t_point = time.time()
for ep in range(etat["epoque"], args.epoques + 1):
    lots = donnees.Lots(D, "train", vocab, args.n_mus, args.n_mol, args.n_parf, args.n_mush, args.graine, ep)
    debut = etat["pas"] if ep == etat["epoque"] else 0
    sous = torch.utils.data.Subset(lots, range(debut, len(lots)))
    print(f"époque {ep} : {len(lots)} pas, reprise au pas {debut}", flush=True)
    somme, compte, nb, saute, non_fini, t0 = {}, {}, 0, 0, 0, time.time()
    somme_ep, compte_ep = {}, {}  # cumuls de toute l'époque, pour la ligne de résumé de pertes.csv
    for b in donnees.chargeur(sous, args.processus):
        b = donnees.sur(b, device)
        poids_croise = min(1.0, etat["pas_total"] / max(1, args.echauffement))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device != "cpu")):
            L = pertes(b, poids_croise)
        opt.zero_grad(set_to_none=True)
        L["total"].backward()
        # avant l'écrêtage : s'il y a un nan, l'écrêtage abîme tous les gradients et on ne saurait plus d'où
        # il venait. Un passage de plus sur les gradients coûte quelques millisecondes sur 9 s de pas.
        branches = normes_gradient()
        norme = torch.tensor(modele.ecreter(params, 1.0))
        # un seul gradient non fini rendrait la norme non finie, donc le facteur d'écrêtage aussi, et tous les
        # poids deviendraient nan d'un coup : on préfère sauter le pas
        if torch.isfinite(norme):
            opt.step()
        else:
            saute += 1
            if saute <= 20:  # les vingt premiers : de quelle branche vient le gradient non fini
                coupables = [k for k, v in branches.items() if not np.isfinite(v)]
                print(f"  pas {etat['pas'] + 1} sauté : norme {'inf' if torch.isinf(norme) else 'nan'}, "
                      f"branches non finies : {coupables or 'aucune (débordement du cumul seulement)'}",
                      flush=True)
        etat["pas"] += 1
        etat["pas_total"] += 1
        nb += 1
        for k, v in L.items():  # les moyennes ignorent les pas non finis, sinon un seul nan salit tout le journal
            v = float(v.detach())
            somme[k] = somme.get(k, 0.0) + (v if np.isfinite(v) else 0.0)
            compte[k] = compte.get(k, 0) + int(np.isfinite(v))
            somme_ep[k] = somme_ep.get(k, 0.0) + (v if np.isfinite(v) else 0.0)
            compte_ep[k] = compte_ep.get(k, 0) + int(np.isfinite(v))
        non_fini += int(not np.isfinite(float(L["total"].detach())))
        if nb % args.trace == 0:
            memoire = (max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))
                       / 2 ** 30 if device != "cpu" else 0)
            ligne_csv(f"{args.sortie}/pertes_pas.csv",
                      {"epoque": ep, "pas": etat["pas"], "pas_total": etat["pas_total"],
                       "croise_poids": round(poids_croise, 3), "s_par_pas": round((time.time() - t0) / nb, 2),
                       "pic_memoire_go": round(memoire, 2), "pas_sautes": saute,
                       "pas_non_finis": non_fini, "norme_gradient": round(float(norme), 2)}
                      | {k: round(v / max(compte[k], 1), 4) for k, v in somme.items()} | branches)
            moy = lambda k: somme.get(k, 0.0) / max(compte.get(k, 0), 1)
            print(f"  époque {ep} pas {etat['pas']} : total {moy('total'):.3f}  "
                  + " ".join(f"{k}={moy(k):.3f}" for k in ["rec_mus", "rec_txt", "rec_mol", "croise",
                                                           "nce_mus", "fam", "va", "ae"])
                  + f"  (|g| {float(norme):.1f}, {(time.time() - t0) / nb:.2f} s/pas, pic {memoire:.2f} Go"
                  + (f", {saute} pas sautés, {non_fini} non finis" if saute or non_fini else "")
                  + ")", flush=True)
            somme, compte = {}, {}  # chaque ligne couvre les --trace derniers pas, pas toute l'époque :
            # une moyenne cumulée sur 15 925 pas devient insensible aux progrès récents et aplatit les courbes
        if time.time() - t_point > args.minutes * 60:
            point("dernier.pt")
            t_point = time.time()
            print(f"  -> point de sauvegarde (pas {etat['pas_total']})", flush=True)
        if args.pas_max and etat["pas_total"] >= args.pas_max:
            break
    ligne_csv(f"{args.sortie}/pertes.csv",
              {"epoque": ep, "pas": nb, "heures": round((time.time() - t0) / 3600, 2), "pas_sautes": saute,
               "pas_non_finis": non_fini}
              | {k: round(v / max(compte_ep[k], 1), 4) for k, v in somme_ep.items()})
    point("dernier.pt")
    point(f"epoque{ep}.pt", avec_opt=False)
    etat["epoque"], etat["pas"] = ep + 1, 0
    if args.pas_max and etat["pas_total"] >= args.pas_max:
        break
point("dernier.pt")
print("fini ->", args.sortie)
