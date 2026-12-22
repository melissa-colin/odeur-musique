"""Décodeur texte de la v2 : z -> fiche, par *prefix tuning* d'un petit modèle de langage gelé.

Un **adaptateur** transforme z (512) en k vecteurs d'embedding placés en préfixe des jetons de la fiche ; le
modèle de langage écrit la suite. Ce qui s'entraîne, c'est l'adaptateur, avec l'entropie croisée du modèle de
langage sur les jetons de la fiche : aucune cible intermédiaire, pas de régression vers des embeddings.
Les poids du modèle de langage, eux, ne bougent jamais.

`perte_texte(z, ids_jetons)` est dérivable par rapport à z : l'entraîneur de la v2 l'ajoute telle quelle à ses
autres pertes, z arrivant du tronc commun. Le mode `entrainer` ci-dessous n'entraîne que le décodeur, sur les z
déjà exportés dans `final/demo/` : il sert à essayer le code de bout en bout et à mesurer le coût d'un pas.

Modèle de langage : `distilgpt2` (82 M de paramètres, 6 couches, embeddings de 768). Choisi parce qu'il est
anglais comme nos fiches, qu'il se télécharge sans compte, et qu'il est assez petit pour que la rétropropagation
jusqu'au préfixe tienne dans les 4 Go du PC (gpt2, 124 M, marche aussi : `--lm gpt2`).

  python texte.py entrainer [--nb 20000] [--epoques 3]
  python texte.py evaluer [--nb 300]
  python texte.py generer --texte "rose et vanille, doux" | --id MATIERE-vanilla | --audio son.mp3
  python texte.py cout [--lot 256]      # temps et mémoire d'un pas, pour l'entraînement conjoint
"""
import os
import re
import sys
import csv
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM

import commun

LM = "distilgpt2"


class DecodeurTexte(nn.Module):
    """z -> fiche. Seul `self.adaptateur` est entraîné ; le modèle de langage reste gelé."""

    def __init__(self, lm=LM, k=8, dz=512, h=1024):
        super().__init__()
        self.k = k
        self.tok = AutoTokenizer.from_pretrained(lm)
        self.lm = AutoModelForCausalLM.from_pretrained(lm).eval().requires_grad_(False)
        d = self.lm.get_input_embeddings().embedding_dim
        self.adaptateur = nn.Sequential(nn.Linear(dz, h), nn.GELU(), nn.Linear(h, k * d))
        nn.init.normal_(self.adaptateur[-1].weight, std=0.02)  # préfixe de départ à l'échelle des embeddings
        nn.init.zeros_(self.adaptateur[-1].bias)

    def prefixe(self, z):
        return self.adaptateur(z).view(len(z), self.k, -1)

    def jetons(self, textes, long_max=64):
        """Textes -> listes de jetons, terminées par la fin de phrase (pour que le modèle apprenne à s'arrêter)."""
        decoupe = self.tok(list(textes), truncation=True, max_length=long_max - 1)["input_ids"]
        return [j + [self.tok.eos_token_id] for j in decoupe]

    def perte_texte(self, z, ids_jetons):
        """z (B, 512) et les jetons des B fiches -> entropie croisée du modèle de langage sur la fiche."""
        dev, n = z.device, max(len(j) for j in ids_jetons)
        x = torch.full((len(z), n), self.tok.eos_token_id, device=dev)
        m = torch.zeros((len(z), n), dtype=torch.long, device=dev)
        for i, j in enumerate(ids_jetons):
            x[i, :len(j)] = torch.tensor(j, device=dev)
            m[i, :len(j)] = 1
        e = torch.cat([self.prefixe(z), self.lm.get_input_embeddings()(x)], 1)
        masque = torch.cat([torch.ones(len(z), self.k, dtype=torch.long, device=dev), m], 1)
        cible = torch.cat([torch.full((len(z), self.k), -100, device=dev),
                           torch.where(m.bool(), x, torch.full_like(x, -100))], 1)
        return self.lm(inputs_embeds=e, attention_mask=masque, labels=cible).loss

    @torch.no_grad()
    def ecrire(self, z, n=1, max_jetons=60, temperature=0.9):
        """z (512) ou (B, 512) -> fiches générées (n par z si z est unique)."""
        e = self.prefixe(z[None] if z.dim() == 1 else z)
        if n > 1:
            e = e.repeat(n, 1, 1)
        s = self.lm.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=e.device),
                             do_sample=True, top_p=0.9, temperature=temperature, max_new_tokens=max_jetons,
                             no_repeat_ngram_size=4,  # sinon un adaptateur peu entraîné boucle (« with a vanilla note »)
                             pad_token_id=self.tok.eos_token_id)
        return [" ".join(self.tok.decode(t, skip_special_tokens=True).split()) for t in s]


def charger(sortie, dev):
    d = torch.load(f"{sortie}/adaptateur_texte.pt", map_location="cpu", weights_only=False)
    dec = DecodeurTexte(d["lm"], d["k"]).to(dev)
    dec.adaptateur.load_state_dict(d["adaptateur"])
    return dec.eval()


def mots(t):
    return set(re.findall(r"[a-z]{3,}", t.lower())) - {"sensory"}


def recouvrement(a, b):
    """F1 sur les mots de 3 lettres ou plus : 1 = mêmes mots, 0 = aucun mot commun."""
    A, B = mots(a), mots(b)
    return 2 * len(A & B) / (len(A) + len(B)) if A and B else 0.0


# ---------------------------------------------------------------- commandes

def entrainer(args):
    dev = commun.choisir_gpu()
    ids, z, textes = commun.donnees_texte()
    test = commun.en_test(ids)
    rng = np.random.default_rng(0)
    tr = np.where(~test)[0]
    if args.nb:
        tr = rng.choice(tr, min(args.nb, len(tr)), replace=False)
    va = np.where(test)[0][:1024]
    print(f"{len(tr)} fiches d'entraînement, {len(va)} de validation, modèle de langage {args.lm} sur {dev}")

    dec = DecodeurTexte(args.lm, args.k).to(dev)
    J, Jva = dec.jetons([textes[i] for i in tr]), dec.jetons([textes[i] for i in va])
    Z = torch.from_numpy(z)
    opt = torch.optim.AdamW(dec.adaptateur.parameters(), lr=args.lr)
    os.makedirs(args.sortie, exist_ok=True)
    lignes, meilleure = [], float("inf")
    for ep in range(1, args.epoques + 1):
        ordre, somme, t0 = rng.permutation(len(tr)), 0.0, time.time()
        for b in range(0, len(ordre), args.lot):
            k = ordre[b:b + args.lot]
            perte = dec.perte_texte(Z[tr[k]].to(dev), [J[i] for i in k])
            opt.zero_grad()
            perte.backward()
            opt.step()
            somme += float(perte.detach()) * len(k)
        with torch.no_grad():
            pv = [float(dec.perte_texte(Z[va[b:b + args.lot]].to(dev), Jva[b:b + args.lot])) * len(va[b:b + args.lot])
                  for b in range(0, len(va), args.lot)]
        pt, pv = somme / len(ordre), sum(pv) / len(va)
        print(f"époque {ep} : perte train {pt:.3f}  val {pv:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        lignes.append((ep, round(pt, 4), round(pv, 4)))
        if pv < meilleure:
            meilleure = pv
            torch.save({"adaptateur": dec.adaptateur.state_dict(), "k": args.k, "lm": args.lm, "epoque": ep},
                       f"{args.sortie}/adaptateur_texte.pt")
    with open(f"{args.sortie}/pertes_texte.csv", "w", newline="") as f:
        csv.writer(f).writerows([("epoque", "perte_train", "perte_val")] + lignes)
    print(f"-> {args.sortie}/adaptateur_texte.pt (meilleure perte val {meilleure:.3f})")


def evaluer(args):
    dev = commun.choisir_gpu()
    ids, z, textes = commun.donnees_texte()
    test = np.where(commun.en_test(ids))[0]
    test = np.random.default_rng(1).choice(test, min(args.nb, len(test)), replace=False)
    dec = charger(args.sortie, dev)
    Z = torch.from_numpy(z[test]).to(dev)
    gen = []
    for b in range(0, len(test), 32):
        gen += dec.ecrire(Z[b:b + 32], temperature=args.temperature)
    vrai = [textes[i] for i in test]

    # témoin : la même fiche générée comparée à une *autre* vraie fiche. Sans lui on ne sait pas si le décodeur
    # écrit quelque chose qui dépend de z, ou seulement du vocabulaire générique des fiches.
    melange = np.random.default_rng(2).permutation(len(gen))
    rec = [recouvrement(g, v) for g, v in zip(gen, vrai)]
    rec_temoin = [recouvrement(gen[i], vrai[melange[i]]) for i in range(len(gen))]
    E = commun.features.bge(gen + vrai, dev)  # bge normalise : le produit scalaire est le cosinus
    cos = (E[:len(gen)] * E[len(gen):]).sum(1)
    temoin = (E[:len(gen)] * E[len(gen):][melange]).sum(1)
    with open(f"{args.sortie}/exemples_texte.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("id", "recouvrement_mots", "cos_bge", "vraie_fiche", "fiche_generee"))
        for i, g, v, r, c in zip(ids[test], gen, vrai, rec, cos):
            w.writerow((i, round(r, 3), round(float(c), 3), v[:300], g[:300]))
    print(f"\n{len(test)} fiches du test (température {args.temperature})")
    print(f"  recouvrement des mots : {np.mean(rec):.3f}   (témoin, fiche mal appariée : {np.mean(rec_temoin):.3f})")
    print(f"  similarité bge : {cos.mean():.3f}   (témoin : {temoin.mean():.3f})")
    print(f"-> {args.sortie}/exemples_texte.csv")
    for i in range(min(3, len(gen))):
        print(f"\n  {ids[test[i]]}\n   vrai   : {vrai[i][:160]}\n   généré : {gen[i][:160]}")


def generer(args):
    dev = commun.choisir_gpu()
    titre, z = commun.z_requete(args, dev)
    dec = charger(args.sortie, dev)
    print(f"\n=== {titre}\n")
    for f in dec.ecrire(torch.from_numpy(z).to(dev), n=args.k_fiches, temperature=args.temperature):
        print(" -", f)


def cout(args):
    """Temps et mémoire d'un pas, pour savoir ce que coûterait le décodeur dans l'entraînement conjoint."""
    dev = commun.choisir_gpu()
    dec = DecodeurTexte(args.lm, args.k).to(dev)
    opt = torch.optim.AdamW(dec.adaptateur.parameters(), lr=1e-3)
    # fiche factice tronquée à la longueur maximale de l'entraînement : le pas le plus coûteux, et reproductible
    J = dec.jetons(["sensory: rose, vanilla, powdery, amber, musk, sandalwood, bergamot, iris, " * 4] * args.lot)
    Z = torch.randn(args.lot, 512, device=dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        if i == 3:  # 3 pas de chauffe
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        perte = dec.perte_texte(Z, J)
        opt.zero_grad()
        perte.backward()
        opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()
    print(f"lot {args.lot}, {args.lm}, préfixe k={args.k} : {(time.time() - t0) / 3 * 1000:.0f} ms par pas"
          + (f", {torch.cuda.max_memory_allocated() / 2**30:.2f} Go" if dev == "cuda" else f" ({dev})"))
    print(f"adaptateur : {sum(p.numel() for p in dec.adaptateur.parameters()) / 1e6:.1f} M paramètres entraînés")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("quoi", choices=["entrainer", "evaluer", "generer", "cout"])
    p.add_argument("--sortie", default=commun.SORTIE)
    p.add_argument("--lm", default=LM)
    p.add_argument("--k", type=int, default=8, help="longueur du préfixe")
    p.add_argument("--lot", type=int, default=32)
    p.add_argument("--epoques", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--nb", type=int, default=0, help="limite le nombre de fiches (0 = tout)")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--k_fiches", type=int, default=3, help="fiches générées par requête")
    if "generer" in sys.argv:
        commun.options_requete(p)
    args = p.parse_args()
    if args.quoi == "evaluer" and not args.nb:
        args.nb = 300
    {"entrainer": entrainer, "evaluer": evaluer, "generer": generer, "cout": cout}[args.quoi](args)
