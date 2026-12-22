"""Évaluation d'un point de sauvegarde de la v2.

Les mesures (a) à (g) sont **exactement celles de `final/code/evaluer.py`** (mêmes jeux, mêmes statistiques,
mêmes repères de hasard). Seule la façon d'obtenir z change : les vecteurs ne sont plus précalculés, on relit
l'audio, les textes et les molécules et on les passe dans les encodeurs affinés. S'y ajoute (h) : la qualité des
trois décodeurs génératifs, et un jeu d'exemples fixe décodé dans les trois modalités.

Tourne pendant que l'entraînement continue (les points sont écrits par renommage atomique) :
  python evaluer.py --modele .../resultats/v2/base                 # le dernier point
  python evaluer.py --modele .../resultats/v2/base --point epoque1.pt
Écrit <sortie>/resultats.json, <sortie>/exemples/ (wav, fiches, SMILES).
"""
import os
import sys
import json
import csv
import argparse
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr

import donnees
import modele
import commun
import musique as dec_mus
import molecule as dec_mol
import texte as dec_txt

p = argparse.ArgumentParser()
p.add_argument("--modele", default=f"{donnees.RACINE}/resultats/v2/base")
p.add_argument("--point", default="dernier.pt")
p.add_argument("--sortie", default="")
p.add_argument("--n_test", type=int, default=1000, help="paires musique du test pour (a)")
p.add_argument("--n_moy", type=int, default=2000, help="audios du train pour le z moyen (centrage)")
p.add_argument("--n_gen", type=int, default=200, help="éléments du test pour les mesures de génération")
p.add_argument("--duree", type=float, default=8.0, help="secondes de musique générée pour les exemples")
p.add_argument("--sans_exemples", action="store_true")
args = p.parse_args()
SORTIE = args.sortie or f"{args.modele}/eval_{os.path.splitext(args.point)[0]}"
os.makedirs(f"{SORTIE}/exemples", exist_ok=True)

torch.set_num_threads(8)
torch.set_grad_enabled(False)
device = modele.choisir_gpu()
# lecture sûre pendant l'entraînement : entrainer.py écrit ses points par renommage atomique, donc le fichier
# qu'on vient d'ouvrir reste celui qu'on lit même s'il est remplacé entre-temps
mod, pt = modele.charger_point(f"{args.modele}/{args.point}", device)
mg = mod.dec_musique.musicgen
D = donnees.tables()
FAM = donnees.ACCORDS
U = donnees.U
R = {"point": args.point, "epoque": pt["epoque"], "pas_total": pt["pas_total"]}
print(f"point {args.point} : époque {pt['epoque']}, {pt['pas_total']} pas", flush=True)


# ---------------------------------------------------------------- z des trois modalités, depuis le brut

def z_textes(textes, lot=64):
    out = []
    for i in range(0, len(textes), lot):
        out.append(mod.encoder("texte", donnees.sur(donnees.lot_texte(textes[i:i + lot]), device)))
    return torch.cat(out).float()


def z_audios(taches, lot=16):
    """taches = [(chemin, [débuts])] -> un z par fichier (moyenne des z des extraits, renormalisée)."""
    out = []
    for chemin, debuts in taches:
        zs = []
        for i in range(0, len(debuts), lot):
            e = donnees.lot_audio([(chemin, d) for d in debuts[i:i + lot]])
            zs.append(mod.encoder("audio", donnees.sur(e, device)))
        out.append(F.normalize(torch.cat(zs).float().mean(0), dim=-1))
    return torch.stack(out)


def z_molecules(smiles, lot=64):
    out = []
    for i in range(0, len(smiles), lot):
        e = donnees.lot_molecule(smiles[i:i + lot], pt["cfg"]["vocab_smiles"])
        out.append(mod.encoder("mol", donnees.sur(e, device)))
    return torch.cat(out).float()


def C(z):
    return torch.sigmoid(mod.c(z)).cpu().numpy()


def centrer(z, moy):
    return F.normalize(z - moy, dim=-1)


def rho(a, b):
    return round(float(spearmanr(a, b)[0]), 3)


def noter(nom, r):
    R[nom] = r
    print(f"\n== {nom}\n{json.dumps(r, ensure_ascii=False, default=float)}", flush=True)


def retrouver(za, zb):
    """Paires (za[i], zb[i]) : rang de la bonne paire parmi toutes, dans les deux sens (0 = premier)."""
    S = (za @ zb.T).cpu().numpy()
    r, rt = (S > np.diag(S)[:, None]).sum(1), (S.T > np.diag(S)[:, None]).sum(1)
    return {"n_candidats": len(S), "rappel@1": round(float(np.mean(r < 1)), 3), "rappel@10": round(float(np.mean(r < 10)), 3),
            "rang_median": float(np.median(r) + 1), "inverse_rappel@10": round(float(np.mean(rt < 10)), 3),
            "hasard_rappel@10": round(10 / len(S), 4)}


AUDIO = donnees.table_audio()


def taches_musiques(ids, n_extraits=1):
    """Pour les musiques d'entraînement/test : le même extrait qu'à l'entraînement (n_extraits = 1)."""
    t = []
    for i in ids:
        c, d, lg = AUDIO.get(i, (None, "", False))
        t.append((c, [donnees.debut_extrait(i, d, lg)] if n_extraits == 1 else features_debuts(c)))
    return t


def features_debuts(chemin):
    import features
    return features.debuts(chemin)


def textes_de(ids):
    return [donnees.lire_texte(i) for i in ids]


rng = np.random.default_rng(0)
test = donnees.indices(D, "mus", "test")

# ------------------------------------------------- (a) retrouver le texte
k = rng.choice(test, size=min(args.n_test, len(test)), replace=False)
ids = D["mus_id"][k]
za_test = z_audios(taches_musiques(ids))
zt_test = z_textes(textes_de(ids))
noter("a_audio_texte", retrouver(za_test, zt_test))
km = donnees.indices(D, "mol", "test")
ids_m = D["mol_id"][km]
smi_test = [donnees.lire_smiles(i) for i in ids_m]
noter("a_mol_texte", retrouver(z_molecules(smi_test), z_textes(textes_de(ids_m))))

# ------------------------------------------------- (b) V/A prédites vs humaines (test)
kh = donnees.indices(D, "mus", "test", humaine=True)
zpar = z_textes(textes_de(D["parf_id"]))
if len(kh) > 2:
    ids_h = D["mus_id"][kh]
    za_h = z_audios(taches_musiques(ids_h))
    c_a, c_t = C(za_h)[:, 21:], C(z_textes(textes_de(ids_h)))[:, 21:]
    va, vah = D["mus_va"][kh], D["mus_vah"][kh]
    noter("b_va", {"n": len(kh), **{f"rho_{n}_{q}": rho(cc[vah[:, d], d], va[vah[:, d], d])
                                    for d, n in enumerate("VA") for q, cc in [("audio", c_a), ("texte", c_t)]}})
    # V/A humaine d'une musique vs V/A moyenne (surtout lexique) de ses 10 parfums voisins dans z
    ok = ~np.isnan(D["parf_va"]).any(1)
    nv = min(10, int(ok.sum()))
    v = torch.topk((za_h - za_h.mean(0)) @ (zpar[ok] - zpar[ok].mean(0)).T, nv, dim=1).indices.cpu().numpy()
    moyv = D["parf_va"][ok][v].mean(1)
    noter("b_voisins_va", {n: rho(moyv[vah[:, d], d], va[vah[:, d], d]) for d, n in enumerate("VA")})

# ------------------------------------------------- jeux d'éval humains (audio relu, <= 6 extraits comme en v1)
ev = pd.read_csv(f"{U}/eval/index.csv", keep_default_na=False, dtype=str)
ev = ev[ev.audio == "True"]
e_ids = list(ev.id)
ze = z_audios([(f"{U}/eval/audio/{i}{e}", features_debuts(f"{U}/eval/audio/{i}{e}"))
               for i, e in zip(ev.id, ev.ext_audio)])
pos_e = {i: n for n, i in enumerate(e_ids)}
cibles = {i: json.load(open(f"{U}/eval/cibles/{i}.json")) for i in e_ids}

# ------------------------------------------------- (c) goût
GOUTS = ["sweet", "bitter", "sour", "salty"]
mots = GOUTS + ["spicy"]
gabarits = ["{}", "a {} taste", "it tastes {}"]
zg = z_textes([g.format(m) for m in mots for g in gabarits])
zg = F.normalize(zg.view(len(mots), len(gabarits), -1).mean(1), dim=-1)
cles = {"taste_affect": "target_{}_pct", "sonic_seasoning": "target_{}", "crosscultural_taste": "target_{}"}
lignes = []
for i in e_ids:
    for membre in cibles[i].values():
        if membre.get("dataset") in cles:
            lignes.append({"id": i, "dataset": membre["dataset"]} | {m: membre.get(cles[membre["dataset"]].format(
                "hot" if m == "spicy" else m)) for m in mots})
G = pd.DataFrame(lignes).drop_duplicates(["id", "dataset"])
simg = (ze @ zg.T).cpu().numpy()
simg[:, :4] -= simg[:, :4].mean(1, keepdims=True)  # préférence relative entre les 4 goûts de base
for ds, g in G.groupby("dataset"):
    s = simg[[pos_e[i] for i in g.id]]
    r = {"n": len(g)}
    for j, m in enumerate(mots):
        o = g[m].notna().values
        r[f"rho_{m}"] = rho(s[o, j], g[m].values[o].astype(float)) if o.sum() > 2 else None
    cible4 = g[GOUTS].values.astype(float)
    o = ~np.isnan(cible4).any(1)
    r["top1"] = round(float((s[o, :4].argmax(1) == cible4[o].argmax(1)).mean()), 3)  # hasard ~0,25
    noter(f"c_gout_{ds}", r)

# ------------------------------------------------- (d) Diatonic
VERS_4 = {"Floral": "Floral", "Powdery": "Floral", "Fruity": "Floral",
          "Fresh": "Fresh", "Citrus": "Fresh", "Green": "Fresh", "Aquatic": "Fresh", "Fougère": "Fresh",
          "Oriental": "Oriental", "Spicy": "Oriental", "Sweet": "Oriental", "Gourmand": "Oriental",
          "Resinous": "Oriental", "Creamy": "Oriental", "Animal": "Oriental",
          "Woody": "Woody", "Earthy": "Woody", "Chypre": "Woody", "Leathery": "Woody", "Smoky": "Woody"}
FAM4 = ["Floral", "Fresh", "Oriental", "Woody"]
M4 = np.zeros((21, 4))  # 21 familles -> 4 (Synthetic ignoré)
for i, f in enumerate(FAM):
    if f in VERS_4:
        M4[i, FAM4.index(VERS_4[f])] = 1
vers4 = lambda p21: (p21 @ M4) / (p21 @ M4).sum(-1, keepdims=True)
modes = [i for i in e_ids if i.startswith("DIATONIC-exp2_")]
if modes:
    votes = np.array([[cibles[i][i]["target_family_votes"].get(f, 0) for f in FAM4] for i in modes], float)
    votes /= votes.sum(1, keepdims=True)
    z_modes = ze[[pos_e[i] for i in modes]]
    fam_parf = D["parf_fam"]
    voisins = np.argsort(-(z_modes @ zpar.T).cpu().numpy(), 1)[:, :50]
    predictions = {"c": vers4(C(z_modes)[:, :21]),
                   "vote_50_parfums": np.array([vers4(fam_parf[v] / fam_parf[v].sum(1, keepdims=True)).mean(0)
                                                for v in voisins])}
    r = {"modes": [m.split("_")[-1] for m in modes], "votes": votes.round(3).tolist(),
         "toujours_floral_top1": int((votes.argmax(1) == 0).sum())}
    vc = votes - votes.mean(0)
    for nom, pred in predictions.items():
        pc = pred - pred.mean(0)  # centré : seules les différences entre modes comptent
        r[nom] = {"top1": int((pred.argmax(1) == votes.argmax(1)).sum()),
                  "r_moyen": round(float(np.nanmean([pearsonr(pred[j], votes[j])[0] if pred[j].std() > 0 else np.nan
                                                     for j in range(len(modes))])), 3),
                  "top1_centre": int((pc.argmax(1) == vc.argmax(1)).sum()),
                  "r_centre": round(float(pearsonr(pc.ravel(), vc.ravel())[0]), 3)}
    noter("d_diatonic", r)

# ------------------------------------------------- (e) Seeing Scent
modes = [i for i in e_ids if i.startswith("SEEINGSCENT-")]
if modes:
    textes = {i: [t for t in cibles[i][i]["target_texts"] if t.strip()] for i in modes}
    tous = sorted({t for v in textes.values() for t in v})
    zt = z_textes(tous)
    pos_t = {t: n for n, t in enumerate(tous)}
    za = ze[[pos_e[i] for i in modes]]
    S = np.array([[(za[a] @ zt[[pos_t[t] for t in textes[j]]].T).mean().item() for j in modes]
                  for a in range(len(modes))])
    Sc = S - S.mean(0) - S.mean(1, keepdims=True) + S.mean()  # double centrage
    n = len(modes)
    perms = [sum(Sc[i, q[i]] for i in range(n)) for q in itertools.permutations(range(n))]
    bons = []
    for j, i in enumerate(modes):
        bons += list(((zt[[pos_t[t] for t in textes[i]]] @ (za - za.mean(0)).T).cpu().numpy()).argmax(1) == j)
    noter("e_seeing_scent", {"top1_centre": int((Sc.argmax(1) == np.arange(n)).sum()),
                             "p_permutation": round(float(np.mean(np.array(perms) >= np.trace(Sc) - 1e-12)), 4),
                             "textes_bon_mode": round(float(np.mean(bons)), 3), "n_textes": len(bons),
                             "hasard": round(1 / n, 3)})

# ------------------------------------------------- moyennes pour centrer pubs et Mesz
tous_t = pd.read_csv(f"{U}/index.csv", keep_default_na=False, dtype=str)
tous_t = list(tous_t.id[tous_t.texte == "True"])
moy = {typ: z_textes([donnees.lire_texte(i) for i in tous_t if i.startswith(pref)]).mean(0)
       for pref, typ in [("PARFUM-", "parfum"), ("MATIERE-", "matiere")]}
k = donnees.indices(D, "mus", "train")
k = np.random.default_rng(0).choice(k, size=min(args.n_moy, len(k)), replace=False)
moy["audio"] = z_audios(taches_musiques(D["mus_id"][np.sort(k)])).mean(0)


def sim_va(va_x, va_y):
    """Similarité par la V/A seule : - distance entre V/A standardisées dans chaque ensemble."""
    st = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
    a, b = st(va_x), st(va_y)
    return -np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))


def dossier_audio(d):
    return {os.path.splitext(f)[0]: f"{d}/{f}" for f in sorted(os.listdir(d))} if os.path.isdir(d) else {}


# ------------------------------------------------- (f) pubs : parfum <-> chanson de sa pub
chemins_pubs = dossier_audio(f"{donnees.RACINE}/data/pubs_parfums/audio")
if chemins_pubs:
    P = pd.read_csv(f"{donnees.RACINE}/data/pubs_parfums/paires.csv", keep_default_na=False)
    P = P[P.chanson_id.isin(chemins_pubs)].reset_index(drop=True)
    chansons, parfums = sorted(P.chanson_id.unique()), sorted(P.id.unique())
    P["ip"], P["ic"] = [parfums.index(i) for i in P.id], [chansons.index(c) for c in P.chanson_id]
    zp = z_textes([donnees.lire_texte(i) for i in parfums])
    zc = z_audios([(chemins_pubs[c], features_debuts(chemins_pubs[c])) for c in chansons])
    Sz = (centrer(zp, moy["parfum"]) @ centrer(zc, moy["audio"]).T).cpu().numpy()
    Sva = sim_va(C(zp)[:, 21:23], C(zc)[:, 21:23])

    def rangs(S):
        """Rang (0 = premier) de la bonne chanson pour chaque paire, et du bon parfum dans l'autre sens."""
        bons_c, bons_p = P.groupby("ip").ic.apply(set).to_dict(), P.groupby("ic").ip.apply(set).to_dict()
        r_pc = [int((S[ip, [j for j in range(S.shape[1]) if j not in bons_c[ip]]] > S[ip, ic]).sum())
                for ip, ic in zip(P.ip, P.ic)]
        r_cp = [int((S[[j for j in range(S.shape[0]) if j not in bons_p[ic]], ic] > S[ip, ic]).sum())
                for ip, ic in zip(P.ip, P.ic)]
        return np.array(r_pc), np.array(r_cp)

    def permutation(S, n_perm=10000):
        Sc = S - S.mean(1, keepdims=True) - S.mean(0, keepdims=True) + S.mean()
        obs = Sc[P.ip, P.ic].mean()
        g = np.random.default_rng(0)
        nul = np.array([Sc[P.ip, g.permutation(P.ic.values)].mean() for _ in range(n_perm)])
        return float((1 + (nul >= obs).sum()) / (1 + n_perm))

    r = {"n_paires": len(P), "n_parfums": len(parfums), "n_chansons": len(chansons)}
    for nom, S in [("z", Sz), ("va_seule", Sva)]:
        r_pc, r_cp = rangs(S)
        r[nom] = {"parfum->chanson_rang_median": float(np.median(r_pc) + 1),
                  "chanson->parfum_rang_median": float(np.median(r_cp) + 1),
                  "parfum->chanson_rappel@5": round(float((r_pc < 5).mean()), 3),
                  "p_permutation": round(permutation(S), 4)}
    r["hasard_rang_median"] = (len(chansons) + 1) / 2
    noter("f_pubs", r)

# ------------------------------------------------- (g) Mesz 2023 : improvisation -> arôme parmi 20
AROMES = {1: "orange blossom", 2: "cinnamon", 3: "cedar", 4: "vanilla", 5: "rosemary", 6: "benzoin", 8: "sandalwood",
          9: "Williams Ice Blue aftershave", 10: "mint", 11: "lemon", 12: "jasmine", 13: "lavender", 14: "neroli",
          15: "orange", 16: "smoke", 17: "green leaves", 18: "Ralph Lauren Polo eau de toilette", 19: "chocolate",
          20: "peach", 21: "plum"}  # le n° 7 est perdu
NUM = list(AROMES)
chemins_mesz = dossier_audio(f"{donnees.RACINE}/data/mesz/audio")
if chemins_mesz:
    m_ids = sorted(chemins_mesz)
    lab = np.array([NUM.index(int(i.rsplit("_", 1)[1])) for i in m_ids])
    pian = np.array([i.rsplit("_", 1)[0] for i in m_ids])
    za = z_audios([(chemins_mesz[i], features_debuts(chemins_mesz[i])) for i in m_ids])
    zt = z_textes([f"sensory: {AROMES[n]}" for n in NUM])
    Sz = (centrer(za, moy["audio"]) @ centrer(zt, moy["matiere"]).T).cpu().numpy()
    Sva = sim_va(C(za)[:, 21:23], C(zt)[:, 21:23])

    def mesures(S, n_perm=10000):
        n = S.shape[1]
        Rg = 1 + (S[:, None, :] > S[:, :, None]).sum(-1)
        idx = np.arange(len(S))
        r = Rg[idx, lab]
        Sc = S - S.mean(1, keepdims=True) - S.mean(0, keepdims=True) + S.mean()
        M = np.stack([S[lab == a].mean(0) if (lab == a).any() else np.zeros(n) for a in range(n)])
        Mc = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
        g = np.random.default_rng(0)
        nul_r, nul_s, nul_m = [], [], []
        for _ in range(n_perm):
            q = lab.copy()
            for x in np.unique(pian):
                q[pian == x] = g.permutation(lab[pian == x])
            nul_r.append(Rg[idx, q].mean())
            nul_s.append(Sc[idx, q].mean())
            nul_m.append(Mc[np.arange(n), g.permutation(n)].mean())
        return {"rang_moyen": round(float(r.mean()), 2), "top1": round(float((r == 1).mean()), 3),
                "top3": round(float((r <= 3).mean()), 3),
                "p_rang": float((1 + (np.array(nul_r) <= r.mean()).sum()) / (1 + n_perm)),
                "p_impro": float((1 + (np.array(nul_s) >= Sc[idx, lab].mean()).sum()) / (1 + n_perm)),
                "arome_rang_moyen": round(float((1 + (M > np.diag(M)[:, None]).sum(1)).mean()), 2),
                "p_arome": float((1 + (np.array(nul_m) >= np.diag(Mc).mean()).sum()) / (1 + n_perm))}

    noter("g_mesz", {"hasard_rang_moyen": 10.5, "z": mesures(Sz), "va_seule": mesures(Sva)})

# ------------------------------------------------- (h) les trois décodeurs génératifs
n_g = min(args.n_gen, len(za_test))
melange = np.random.default_rng(2).permutation(n_g)

# musique : entropie croisée des jetons EnCodec depuis le z de l'audio, depuis celui du texte, et témoin (z mêlé)
ce = {}
ids_g = ids[:n_g]
for nom, zz in [("depuis_audio", za_test[:n_g]), ("depuis_texte", zt_test[:n_g]),
                ("temoin_z_mele", za_test[:n_g][melange])]:
    s, nb = 0.0, 0
    for i in range(0, n_g, 8):
        e = donnees.lot_audio([(c, d[0]) for c, d in taches_musiques(ids_g[i:i + 8])])
        codes = modele.codes_encodec(mg, e["y32"].to(mg.device))
        s += float(mod.dec_musique.perte_musicgen(zz[i:i + 8].to(mg.device), codes)) * len(codes)
        nb += len(codes)
    ce[nom] = round(s / max(nb, 1), 4)
noter("h_musique", ce | {"hasard": round(float(np.log(mg.decoder.config.vocab_size)), 3)})

# texte : fiches écrites depuis le z de l'audio de la musique, comparées à la vraie fiche
import features  # noqa: E402  (bge gelé : la mesure ne dépend pas du modèle évalué)
vrai = textes_de(ids_g)
za_g = za_test[:n_g]
gen = []
for i in range(0, n_g, 32):
    gen += mod.dec_texte.ecrire(za_g[i:i + 32], temperature=0.9)
rec = [dec_txt.recouvrement(g, v) for g, v in zip(gen, vrai)]
rec_t = [dec_txt.recouvrement(gen[i], vrai[melange[i]]) for i in range(n_g)]
E = features.bge(gen + vrai, device)
cos = (E[:n_g] * E[n_g:]).sum(1)
cos_t = (E[:n_g] * E[n_g:][melange]).sum(1)
noter("h_texte", {"n": n_g, "recouvrement_mots": round(float(np.mean(rec)), 3),
                  "recouvrement_temoin": round(float(np.mean(rec_t)), 3),
                  "cos_bge": round(float(cos.mean()), 3), "cos_bge_temoin": round(float(cos_t.mean()), 3)})
with open(f"{SORTIE}/exemples_texte.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(("id", "recouvrement", "cos_bge", "vraie_fiche", "fiche_generee"))
    for i, g_, v, r_, c_ in zip(ids_g, gen, vrai, rec, cos):
        w.writerow((i, round(r_, 3), round(float(c_), 3), v[:300], g_[:300]))

# molécule : SMILES écrits depuis le z du graphe (propre) et depuis le z du texte (croisé)
z_mol_test = z_molecules(smi_test)
z_txtmol_test = z_textes(textes_de(ids_m))
vus = {c for c in (dec_mol.canonique(donnees.lire_smiles(i)) for i in D["mol_id"][donnees.indices(D, "mol", "train")]) if c}
r = {"n_test": len(smi_test), "deja_vus_train": len(vus)}
emp_a = [commun.empreinte(s) for s in smi_test]
mel = np.random.default_rng(3).permutation(len(smi_test))
for nom, zz in [("depuis_graphe", z_mol_test), ("depuis_texte", z_txtmol_test)]:
    sortie = []
    for i in range(0, len(smi_test), 128):
        sortie += mod.dec_molecule.ecrire(zz[i:i + 128], n=1, temperature=0.9)
    can = [dec_mol.canonique(s) for s in sortie]
    valide = [c is not None and c != "" for c in can]
    emp_g = [commun.empreinte(s) if v else None for s, v in zip(sortie, valide)]
    paire = lambda a, b: commun.tanimoto(a, b) if a is not None and b is not None else np.nan
    tani = [paire(a, b) for a, b in zip(emp_a, emp_g)]
    temoin = [paire(emp_a[i], emp_g[mel[i]]) for i in range(len(sortie))]
    r[nom] = {"valides": round(float(np.mean(valide)), 3),
              "exact": round(float(np.mean([c == dec_mol.canonique(s) for c, s in zip(can, smi_test)])), 3),
              "tanimoto": None if np.all(np.isnan(tani)) else round(float(np.nanmean(tani)), 3),
              "tanimoto_temoin": None if np.all(np.isnan(temoin)) else round(float(np.nanmean(temoin)), 3),
              "exemples": sortie[:5]}
noter("h_molecule", r)

# ------------------------------------------------- exemples fixes, décodés dans les trois modalités
EXEMPLES = [("texte", "sensory: rose and vanilla, soft and sweet"),
            ("texte", "sensory: fresh citrus, mint, cold and sharp"),
            ("molecule", "O=Cc1ccc(O)c(OC)c1"),
            ("audio", f"{donnees.PROJET}/final/demo/exemples/DEAM-10.mp3")]

if not args.sans_exemples:
    ex = []
    for n, (typ, val) in enumerate(EXEMPLES):
        if typ == "texte":
            z = z_textes([val])
        elif typ == "molecule":
            z = z_molecules([val])
        else:
            z = z_audios([(val, features_debuts(val))])
        c = C(z)[0]
        fiche = mod.dec_texte.ecrire(z, n=1, temperature=0.9)[0]
        smi = mod.dec_molecule.ecrire(z, n=1, temperature=0.9)[0]
        wav = f"{SORTIE}/exemples/ex{n}_{typ}.wav"
        audio = dec_mus.generer_vecteurs(mg, mod.dec_musique(z.to(mg.device)), args.duree, 0)
        dec_mus.ecrire_wav(mg, audio, wav)
        ex.append({"type": typ, "entree": val, "fiche": fiche, "smiles": smi,
                   "smiles_valide": dec_mol.canonique(smi) is not None,
                   "valence": round(float(c[21]), 3), "arousal": round(float(c[22]), 3),
                   "familles_fortes": [FAM[j] for j in np.argsort(-c[:21])[:3]],
                   "wav": os.path.basename(wav)})
        print(f"\n--- exemple {n} ({typ}) : {val[:60]}\n   fiche  : {fiche[:140]}\n   SMILES : {smi}", flush=True)
    json.dump(ex, open(f"{SORTIE}/exemples/exemples.json", "w"), indent=1, ensure_ascii=False)
    R["exemples"] = ex

json.dump(R, open(f"{SORTIE}/resultats.json", "w"), indent=1, ensure_ascii=False, default=float)
print("\n->", f"{SORTIE}/resultats.json")
