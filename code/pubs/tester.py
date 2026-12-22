"""Test du lien odeur -> musique sur de vraies paires faibles (parfum d'une pub <-> chanson de la pub).

Sur deepeirb, dans code/pubs/ (env odeur) :
  python tester.py test --modele ../../resultats/modele_final ../../resultats/modele/po_l03_g1
      -> resultats/pubs_parfums/test.json (+ affichage)
  python tester.py plis            -> data/pubs_parfums/plis/pli_<k>.npz (5 plis par marque, paires d'entraînement)
  python tester.py cv --modele <dossier des modèles réglés> --temoin <modèle témoin>  -> rangs du pli tenu à part

z centrés par type comme requete.py / exporter_demo.py : parfum (texte bge -> branche texte) centré par la moyenne
de tous les parfums ; audio (CLAP -> branche audio) centré par la moyenne de 20 000 musiques du train.
Mesures : rang de la bonne chanson parmi toutes les chansons de pubs (et l'inverse), rappel@1/@5, rang médian,
test de permutation (on mélange les chansons entre les paires), et la même chose avec la V/A prédite seule.
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ICI}/../modele")
import donnees
from modele import charger_modele, choisir_gpu

B = donnees.RACINE
D = f"{B}/data/pubs_parfums"
SORTIE = f"{B}/resultats/pubs_parfums"
os.makedirs(SORTIE, exist_ok=True)


def charger_paires():
    """Paires dont la chanson a été trouvée (statut ok) et a un vecteur CLAP."""
    p = pd.read_csv(f"{D}/paires.csv", keep_default_na=False)
    ids = open(f"{D}/clap_ids.txt").read().split()
    A = np.load(f"{D}/clap.npy")
    p = p[p.chanson_id.isin(ids)].reset_index(drop=True)
    chansons = sorted(p.chanson_id.unique())
    parfums = sorted(p.id.unique())
    A = A[[ids.index(c) for c in chansons]]
    t_ids = donnees.lire_vecteurs("texte_bge")[1]
    pos = {i: k for k, i in enumerate(t_ids)}
    T = donnees.lire_vecteurs("texte_bge")[0][[pos[i] for i in parfums]]
    p["ip"] = [parfums.index(i) for i in p.id]
    p["ic"] = [chansons.index(c) for c in p.chanson_id]
    return p, parfums, chansons, np.array(T, dtype=np.float32), A.astype(np.float32), [pos[i] for i in parfums]


@torch.no_grad()
def z_centres(dossier, T, A, device):
    """z centrés par type (parfums, chansons) + V/A prédites (sigmoïde de c sur le z brut)."""
    mod, cfg = charger_modele(dossier, device)
    D_, X = donnees.charger()
    Z = lambda m, x: torch.cat([mod.encoder(m, torch.as_tensor(np.array(x[i:i + 8192]), device=device).float())
                                for i in range(0, len(x), 8192)])
    t_ids = np.array(donnees.lire_vecteurs("texte_bge")[1])
    r = np.where(np.char.startswith(t_ids, "PARFUM-"))[0]
    moy_parfum = Z("texte", X["texte"][r]).mean(0)
    k = donnees.indices(D_, "mus", "train")
    k = np.random.default_rng(0).choice(k, size=min(20000, len(k)), replace=False)  # comme exporter_demo.py
    moy_audio = Z("audio", X["audio"][np.sort(D_["mus_ia"][k])]).mean(0)
    zp, za = Z("texte", T), Z("audio", A)
    va_p, va_a = torch.sigmoid(mod.c(zp))[:, 21:23], torch.sigmoid(mod.c(za))[:, 21:23]
    zp = F.normalize(zp - moy_parfum, dim=-1)
    za = F.normalize(za - moy_audio, dim=-1)
    return zp.cpu().numpy(), za.cpu().numpy(), va_p.cpu().numpy(), va_a.cpu().numpy()


def rangs(S, p):
    """Rang (0 = premier) de la bonne chanson pour chaque paire (parfum -> chanson) et de bon parfum
    (chanson -> parfum). Les autres bonnes réponses de la même requête ne comptent pas comme concurrentes."""
    bons_c = p.groupby("ip").ic.apply(set).to_dict()
    bons_p = p.groupby("ic").ip.apply(set).to_dict()
    r_pc, r_cp = [], []
    for ip, ic in zip(p.ip, p.ic):
        autres = [j for j in range(S.shape[1]) if j not in bons_c[ip]]
        r_pc.append(int((S[ip, autres] > S[ip, ic]).sum()))
        autres = [j for j in range(S.shape[0]) if j not in bons_p[ic]]
        r_cp.append(int((S[autres, ic] > S[ip, ic]).sum()))
    return np.array(r_pc), np.array(r_cp)


def resume(r, n):
    return {"rappel@1": round(float((r < 1).mean()), 3), "rappel@5": round(float((r < 5).mean()), 3),
            "rang_median": float(np.median(r) + 1), "rang_moyen_centile": round(float((r / (n - 1)).mean()), 3),
            "hasard_rappel@1": round(1 / n, 3), "hasard_rappel@5": round(5 / n, 3), "hasard_rang_median": (n + 1) / 2}


def permutation(S, p, n_perm=10000, graine=0):
    """p-valeur : on mélange les chansons entre les paires ; statistique = cosinus moyen des paires, après
    retrait de la moyenne de chaque ligne et de chaque colonne (sinon un parfum « proche de tout » compte)."""
    Sc = S - S.mean(1, keepdims=True) - S.mean(0, keepdims=True) + S.mean()
    obs = Sc[p.ip, p.ic].mean()
    rng = np.random.default_rng(graine)
    ic = p.ic.values
    nul = np.array([Sc[p.ip, rng.permutation(ic)].mean() for _ in range(n_perm)])
    return {"stat": round(float(obs), 4), "nul_moyenne": round(float(nul.mean()), 4),
            "p": float((1 + (nul >= obs).sum()) / (1 + n_perm))}


def sim_va(va_p, va_a):
    """Similarité par la V/A seule : - distance entre V/A standardisées par type (parfums / chansons)."""
    st = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
    a, b = st(va_p), st(va_a)
    return -np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))


def tout_mesurer(S, p):
    r_pc, r_cp = rangs(S, p)
    return {"parfum->chanson": resume(r_pc, S.shape[1]), "chanson->parfum": resume(r_cp, S.shape[0]),
            "permutation": permutation(S, p)}


def test(dossiers):
    device = choisir_gpu()
    p, parfums, chansons, T, A, _ = charger_paires()
    print(f"{len(p)} paires, {len(parfums)} parfums, {len(chansons)} chansons")
    R = {"n_paires": len(p), "n_parfums": len(parfums), "n_chansons": len(chansons)}
    for d in dossiers:
        zp, za, va_p, va_a = z_centres(d, T, A, device)
        nom = os.path.basename(os.path.normpath(d))
        Sz, Sva = zp @ za.T, sim_va(va_p, va_a)
        beta = np.polyfit(Sva.ravel(), Sz.ravel(), 1)  # part du cosinus expliquée linéairement par la V/A
        R[nom] = {"z": tout_mesurer(Sz, p), "va_seule": tout_mesurer(Sva, p),
                  "z_moins_va": tout_mesurer(Sz - np.polyval(beta, Sva), p),
                  "correlation_z_va": round(float(np.corrcoef(Sz.ravel(), Sva.ravel())[0, 1]), 3),
                  "va_par_paire": {"rho_V": round(float(pd.Series(va_p[p.ip, 0]).corr(pd.Series(va_a[p.ic, 0]), method="spearman")), 3),
                                   "rho_A": round(float(pd.Series(va_p[p.ip, 1]).corr(pd.Series(va_a[p.ic, 1]), method="spearman")), 3)}}
        # exemples : pour chaque paire, la chanson classée première et le cosinus de la bonne
        S = zp @ za.T
        ex = []
        for ip, ic, m, c, a in zip(p.ip, p.ic, p.marque, p.parfum, p.artiste + " - " + p.chanson):
            ex.append({"parfum": f"{m} {c}", "chanson": a, "cos": round(float(S[ip, ic]), 3),
                       "rang": int((S[ip] > S[ip, ic]).sum()) + 1,
                       "premiere": chansons[int(S[ip].argmax())]})
        pd.DataFrame(ex).to_csv(f"{SORTIE}/exemples_{nom}.csv", index=False)
        print(nom, json.dumps(R[nom], indent=1, ensure_ascii=False))
    json.dump(R, open(f"{SORTIE}/test.json", "w"), indent=1, ensure_ascii=False)


def plis(k=5):
    """5 plis par marque (toutes les paires d'une marque dans le même pli : pas de fuite par la marque, ni par
    une chanson reprise par deux parfums de la même marque). Écrit les paires d'entraînement de chaque pli."""
    p, parfums, chansons, T, A, lignes_t = charger_paires()
    marques = p.groupby("marque").size().sort_values(ascending=False)
    pli = {}
    charge = [0] * k
    for m, n in marques.items():  # répartition gloutonne équilibrée
        j = int(np.argmin(charge))
        pli[m] = j
        charge[j] += n
    p["pli"] = p.marque.map(pli)
    os.makedirs(f"{D}/plis", exist_ok=True)
    p.to_csv(f"{D}/plis/paires_plis.csv", index=False)
    for j in range(k):
        tr = p[p.pli != j]
        np.savez(f"{D}/plis/pli_{j}.npz", clap=A[tr.ic.values], texte_ligne=np.array(lignes_t)[tr.ip.values],
                 parfum=tr.ip.values, chanson=tr.ic.values)
        print(f"pli {j} : {len(p) - len(tr)} paires tenues à part, {len(tr)} pour l'entraînement")


def cv(motif, temoin, base):
    """Rangs des paires de chaque pli avec le modèle réglé sans ce pli ; comparés au témoin et au modèle de départ."""
    device = choisir_gpu()
    p = pd.read_csv(f"{D}/plis/paires_plis.csv", keep_default_na=False)
    _, parfums, chansons, T, A, _ = charger_paires()
    R = {}
    for nom, dossiers in [("base", [base] * 5), ("temoin", [temoin.format(k=j) for j in range(5)]),
                          ("regle", [motif.format(k=j) for j in range(5)])]:
        r_pc, r_cp, cos = [], [], []
        for j in range(5):
            zp, za, _, _ = z_centres(dossiers[j], T, A, device)
            S = zp @ za.T
            a, b = rangs(S, p)
            r_pc += list(a[p.pli == j])
            r_cp += list(b[p.pli == j])
        R[nom] = {"parfum->chanson": resume(np.array(r_pc), len(chansons)),
                  "chanson->parfum": resume(np.array(r_cp), len(parfums))}
        print(nom, json.dumps(R[nom], ensure_ascii=False))
    json.dump(R, open(f"{SORTIE}/cv_{os.path.basename(motif).replace('_pli{k}', '')}.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("quoi", choices=["test", "plis", "cv"])
    ap.add_argument("--modele", nargs="*", default=[f"{B}/resultats/modele_final", f"{B}/resultats/modele/po_l03_g1"])
    ap.add_argument("--temoin", help="motif des modèles témoins, avec {k} pour le pli")
    ap.add_argument("--base", default=f"{B}/resultats/modele_final")
    a = ap.parse_args()
    if a.quoi == "test":
        test(a.modele)
    elif a.quoi == "plis":
        plis()
    else:
        cv(a.modele[0], a.temoin, a.base)
