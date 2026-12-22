"""Décodeur molécule de la v2 : z -> SMILES, caractère par caractère.

Un petit GRU autorégressif (3 couches, 512 unités) entraîné **de zéro** : une couche d'entrée met z (512) à la
forme de l'état caché initial du GRU, puis le réseau écrit le SMILES caractère par caractère. Perte = entropie
croisée sur les caractères, rien d'autre : pas de cible intermédiaire, pas d'empreinte à reconstruire.
Un GRU plutôt qu'un transformeur : les SMILES font ~40 caractères et on n'a que ~8 000 molécules, donc un modèle
récurrent, qui a moins de paramètres et apprend sur peu d'exemples, est plus raisonnable.

`perte_smiles(z, ids_caracteres)` est dérivable par rapport à z : l'entraîneur de la v2 l'ajoute telle quelle à
ses autres pertes, z arrivant du tronc commun. Le mode `entrainer` ci-dessous n'entraîne que le décodeur, sur les
z déjà exportés dans `final/demo/` : il sert à essayer le code de bout en bout et à mesurer le coût d'un pas.

  python molecule.py entrainer [--epoques 60]
  python molecule.py evaluer
  python molecule.py generer --texte "vanille sucrée" | --id MOL-101 | --audio son.mp3
  python molecule.py cout [--lot 256]      # temps et mémoire d'un pas, pour l'entraînement conjoint

Les SMILES ne sont que sur deepeirb (`unifie/molecule/`) : sur le PC, `entrainer` ne trouve rien à lire.
"""
import os
import sys
import csv
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn

import commun

PAD, DEBUT, FIN = 0, 1, 2  # trois caractères spéciaux en tête du vocabulaire


def vocabulaire(smiles):
    return ["<pad>", "<debut>", "<fin>"] + sorted({c for s in smiles for c in s})


def coder(smiles, vocab, long_max=120):
    """SMILES -> [<debut>, caractères, <fin>] ; les caractères inconnus sont sautés."""
    p = {c: i for i, c in enumerate(vocab)}
    return [[DEBUT] + [p[c] for c in s[:long_max] if c in p] + [FIN] for s in smiles]


class DecodeurSmiles(nn.Module):
    """z -> SMILES. z donne l'état caché initial du GRU, qui écrit ensuite les caractères un à un."""

    def __init__(self, vocab, dz=512, d=128, h=512, couches=3, p=0.1):
        super().__init__()
        self.vocab, self.h, self.couches = list(vocab), h, couches
        self.emb = nn.Embedding(len(vocab), d, padding_idx=PAD)
        self.depuis_z = nn.Linear(dz, couches * h)
        self.gru = nn.GRU(d, h, couches, batch_first=True, dropout=p)
        self.sortie = nn.Linear(h, len(vocab))

    def etat(self, z):
        return torch.tanh(self.depuis_z(z)).view(len(z), self.couches, self.h).transpose(0, 1).contiguous()

    def forward(self, z, x):
        y, _ = self.gru(self.emb(x), self.etat(z))
        return self.sortie(y)

    def perte_smiles(self, z, ids_caracteres):
        """z (B, 512) et les B SMILES codés -> entropie croisée sur le caractère suivant."""
        dev, n = z.device, max(len(s) for s in ids_caracteres)
        x = torch.full((len(z), n), PAD, device=dev)
        for i, s in enumerate(ids_caracteres):
            x[i, :len(s)] = torch.tensor(s, device=dev)
        logits = self(z, x[:, :-1])
        return nn.functional.cross_entropy(logits.reshape(-1, len(self.vocab)), x[:, 1:].reshape(-1),
                                           ignore_index=PAD)

    @torch.no_grad()
    def ecrire(self, z, n=5, long_max=120, temperature=0.9):
        """z (512) -> n SMILES tirés au sort (ou un par ligne de z si z est un lot et n = 1)."""
        z = z[None].repeat(n, 1) if z.dim() == 1 else z
        h = self.etat(z)
        x = torch.full((len(z), 1), DEBUT, device=z.device)
        fini, sortie = torch.zeros(len(z), dtype=torch.bool, device=z.device), [[] for _ in range(len(z))]
        for _ in range(long_max):
            y, h = self.gru(self.emb(x), h)
            p = torch.softmax(self.sortie(y[:, -1]) / temperature, -1)
            p[:, PAD] = p[:, DEBUT] = 0
            x = torch.multinomial(p, 1)
            fini |= x[:, 0] == FIN
            for i in torch.where(~fini)[0].tolist():
                sortie[i].append(self.vocab[int(x[i, 0])])
            if fini.all():
                break
        return ["".join(s) for s in sortie]


def charger(sortie, dev):
    d = torch.load(f"{sortie}/decodeur_molecule.pt", map_location="cpu", weights_only=False)
    dec = DecodeurSmiles(d["vocab"], couches=d["couches"]).to(dev)
    dec.load_state_dict(d["poids"])
    return dec.eval()


def canonique(s):
    """Forme canonique du SMILES (pour comparer deux écritures de la même molécule) ; None si invalide."""
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m is not None else None
    except ImportError:  # pas de RDKit sur le PC
        return s


# ---------------------------------------------------------------- commandes

def entrainer(args):
    dev = commun.choisir_gpu()
    ids, z, smi = commun.donnees_molecule()
    if len(ids) == 0:
        sys.exit(f"aucun SMILES dans {commun.RACINE}/unifie/molecule/ (ils ne sont que sur deepeirb)")
    test = commun.en_test(ids)
    tr, va = np.where(~test)[0], np.where(test)[0]
    vocab = vocabulaire([smi[i] for i in tr])
    print(f"{len(tr)} molécules d'entraînement, {len(va)} de test, vocabulaire de {len(vocab)} caractères, {dev}")

    dec = DecodeurSmiles(vocab, couches=args.couches).to(dev)
    S = coder(smi, vocab)
    Z = torch.from_numpy(z)
    opt = torch.optim.AdamW(dec.parameters(), lr=args.lr)
    rng = np.random.default_rng(0)
    os.makedirs(args.sortie, exist_ok=True)
    lignes, meilleure = [], float("inf")
    for ep in range(1, args.epoques + 1):
        dec.train()
        ordre, somme = rng.permutation(tr), 0.0
        for b in range(0, len(ordre), args.lot):
            k = ordre[b:b + args.lot]
            perte = dec.perte_smiles(Z[k].to(dev), [S[i] for i in k])
            opt.zero_grad()
            perte.backward()
            opt.step()
            somme += float(perte.detach()) * len(k)
        dec.eval()
        with torch.no_grad():
            pv = sum(float(dec.perte_smiles(Z[va[b:b + 256]].to(dev), [S[i] for i in va[b:b + 256]])) * len(va[b:b + 256])
                     for b in range(0, len(va), 256)) / len(va)
        pt = somme / len(ordre)
        if ep % 5 == 0 or ep == 1:
            print(f"époque {ep} : perte train {pt:.3f}  test {pv:.3f}", flush=True)
        lignes.append((ep, round(pt, 4), round(pv, 4)))
        if pv < meilleure:
            meilleure = pv
            torch.save({"poids": dec.state_dict(), "vocab": vocab, "couches": args.couches, "epoque": ep},
                       f"{args.sortie}/decodeur_molecule.pt")
    with open(f"{args.sortie}/pertes_molecule.csv", "w", newline="") as f:
        csv.writer(f).writerows([("epoque", "perte_train", "perte_test")] + lignes)
    print(f"-> {args.sortie}/decodeur_molecule.pt (meilleure perte test {meilleure:.3f})")


def evaluer(args):
    """Trois mesures : SMILES valides (RDKit), molécules déjà vues à l'entraînement, Tanimoto avec l'attendue."""
    dev = commun.choisir_gpu()
    ids, z, smi = commun.donnees_molecule()
    test = commun.en_test(ids)
    vus = {c for c in (canonique(smi[i]) for i in np.where(~test)[0]) if c}
    k = np.where(test)[0]
    dec = charger(args.sortie, dev)

    gen, attendu = [], []
    for b in range(0, len(k), 256):
        gen += dec.ecrire(torch.from_numpy(z[k[b:b + 256]]).to(dev), n=1, temperature=args.temperature)
        attendu += [smi[i] for i in k[b:b + 256]]
    can = [canonique(g) for g in gen]
    valide = [c is not None and c != "" for c in can]
    deja_vu = [c in vus for c in can if c]
    # Tanimoto avec la molécule attendue, et le même calcul contre une *autre* molécule du test (témoin) : sans
    # lui on ne sait pas si un Tanimoto de 0,2 veut dire quelque chose ou s'il vient du fond commun des empreintes.
    emp_a = [commun.empreinte(a) for a in attendu]
    emp_g = [commun.empreinte(g) if v else None for g, v in zip(gen, valide)]
    paire = lambda a, b: commun.tanimoto(a, b) if a is not None and b is not None else np.nan
    melange = np.random.default_rng(2).permutation(len(gen))
    tani = [paire(a, b) for a, b in zip(emp_a, emp_g)]
    temoin = [paire(emp_a[i], emp_g[melange[i]]) for i in range(len(gen))]
    with open(f"{args.sortie}/exemples_molecule.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("id", "valide", "deja_vu", "tanimoto", "smiles_attendu", "smiles_genere"))
        for i, a, g, c, v, t in zip(ids[k], attendu, gen, can, valide, tani):
            w.writerow((i, int(v), int(c in vus) if v else "", "" if np.isnan(t) else round(t, 3), a, g))
    res = {"n_test": len(k), "valides": float(np.mean(valide)),
           "deja_vus_parmi_valides": float(np.mean(deja_vu)) if deja_vu else None,
           "tanimoto_moyen": float(np.nanmean(tani)) if not np.all(np.isnan(tani)) else None,
           "tanimoto_temoin": float(np.nanmean(temoin)) if not np.all(np.isnan(temoin)) else None,
           "temperature": args.temperature}
    json.dump(res, open(f"{args.sortie}/resultats_molecule.json", "w"), indent=1)
    print(f"\n{len(k)} molécules du test (température {args.temperature})")
    if not commun.RDKIT:
        print("  (RDKit absent : la validité n'est pas vraiment vérifiée et le Tanimoto n'est pas calculé)")
    nb = lambda x: "—" if x is None else f"{x:.3f}"
    print(f"  SMILES valides : {nb(res['valides'])}")
    print(f"  déjà vus à l'entraînement (parmi les valides) : {nb(res['deja_vus_parmi_valides'])}")
    print(f"  Tanimoto moyen avec la molécule attendue : {nb(res['tanimoto_moyen'])}"
          f"   (témoin, molécule mal appariée : {nb(res['tanimoto_temoin'])})")
    print(f"-> {args.sortie}/exemples_molecule.csv")
    for i in range(min(5, len(gen))):
        print(f"  attendu {attendu[i][:60]}   généré {gen[i][:60]}")


def generer(args):
    dev = commun.choisir_gpu()
    titre, z = commun.z_requete(args, dev)
    dec = charger(args.sortie, dev)
    print(f"\n=== {titre}\n")
    for s in dec.ecrire(torch.from_numpy(z).to(dev), n=args.n_smiles, temperature=args.temperature):
        c = canonique(s)
        print(f" - {s}" + ("" if c else "   (invalide)"))


def cout(args):
    """Temps et mémoire d'un pas, pour savoir ce que coûterait le décodeur dans l'entraînement conjoint."""
    dev = commun.choisir_gpu()
    faux = ["CCO" * 13] * args.lot  # SMILES de 39 caractères, la longueur typique du jeu
    vocab = vocabulaire(faux)
    dec = DecodeurSmiles(vocab, couches=args.couches).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3)
    S, Z = coder(faux, vocab), torch.randn(args.lot, 512, device=dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        if i == 3:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        perte = dec.perte_smiles(Z, S)
        opt.zero_grad()
        perte.backward()
        opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()
    print(f"lot {args.lot}, {args.couches} couches : {(time.time() - t0) / 3 * 1000:.0f} ms par pas"
          + (f", {torch.cuda.max_memory_allocated() / 2**30:.2f} Go" if dev == "cuda" else f" ({dev})"))
    print(f"décodeur : {sum(p.numel() for p in dec.parameters()) / 1e6:.1f} M paramètres entraînés")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("quoi", choices=["entrainer", "evaluer", "generer", "cout"])
    p.add_argument("--sortie", default=commun.SORTIE)
    p.add_argument("--couches", type=int, default=3)
    p.add_argument("--lot", type=int, default=256)
    p.add_argument("--epoques", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("-n", "--n_smiles", type=int, default=5, help="SMILES générés par requête")
    if "generer" in sys.argv:
        commun.options_requete(p, centre="texte_molecule")
    args = p.parse_args()
    {"entrainer": entrainer, "evaluer": evaluer, "generer": generer, "cout": cout}[args.quoi](args)
