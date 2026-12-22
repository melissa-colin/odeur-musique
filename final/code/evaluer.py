"""Évaluation d'un modèle entraîné : split test de index.csv, puis jeux externes (jamais vus à l'entraînement).

Sur deepeirb (env odeur), depuis final/code/ :
  python evaluer.py --modele ../../resultats/modele/drop03_p10     -> <modele>/resultats.json
(a) retrouver le texte d'une musique depuis son audio, et celui d'une molécule depuis son empreinte
(b) valence / arousal prédites vs humaines ; V/A des parfums voisins d'une musique
(c) goût (Taste & Affect, Sonic Seasoning, étude interculturelle)
(d) Diatonic (familles votées pour 7 modes)          (e) Seeing Scent (odeurs décrites librement pour 7 modes)
(f) pubs de parfums : 98 paires parfum <-> chanson    (g) Mesz 2023 : 280 improvisations pour 20 arômes
Comparer des modalités différentes : z centré par type (on retire le z moyen du type, contre les « hubs »).
"""
import json
import argparse
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr

import donnees
from features import bge
from modele import charger_modele, choisir_gpu

p = argparse.ArgumentParser()
p.add_argument("--modele", default=f"{donnees.RACINE}/resultats/modele/drop03_p10")
args = p.parse_args()

torch.set_num_threads(8)
torch.set_grad_enabled(False)
device = choisir_gpu()
mod, cfg = charger_modele(args.modele, device)
D, X = donnees.charger()
FAM = donnees.ACCORDS
R = {}


def Z(m, x, bloc=8192):
    """z (normalisés) d'un tableau de vecteurs gelés, par blocs."""
    return torch.cat([mod.encoder(m, torch.as_tensor(np.array(x[i:i + bloc]), device=device).float())
                      for i in range(0, len(x), bloc)])


def C(z):
    return torch.sigmoid(mod.c(z)).cpu().numpy()


def centrer(z, moy):
    return F.normalize(z - moy, dim=-1)


def rho(a, b):
    return round(float(spearmanr(a, b)[0]), 3)


def noter(nom, r):
    R[nom] = r
    print(f"\n== {nom}\n{json.dumps(r, ensure_ascii=False)}", flush=True)


def retrouver(za, zb):
    """Paires (za[i], zb[i]) : rang de la bonne paire parmi toutes, dans les deux sens (0 = premier)."""
    S = (za @ zb.T).cpu().numpy()
    r, rt = (S > np.diag(S)[:, None]).sum(1), (S.T > np.diag(S)[:, None]).sum(1)
    return {"n_candidats": len(S), "rappel@1": round(float(np.mean(r < 1)), 3), "rappel@10": round(float(np.mean(r < 10)), 3),
            "rang_median": float(np.median(r) + 1), "inverse_rappel@10": round(float(np.mean(rt < 10)), 3),
            "hasard_rappel@10": round(10 / len(S), 4)}


rng = np.random.default_rng(0)
test = donnees.indices(D, "mus", "test")

# ------------------------------------------------- (a) retrouver le texte
k = rng.choice(test, size=min(1000, len(test)), replace=False)
noter("a_audio_texte", retrouver(Z("audio", X["audio"][D["mus_ia"][k]]), Z("texte", X["texte"][D["mus_it"][k]])))
km = donnees.indices(D, "mol", "test")
noter("a_mol_texte", retrouver(Z("mol", X["mol"][D["mol_im"][km]]), Z("texte", X["texte"][D["mol_it"][km]])))

# ------------------------------------------------- (b) V/A prédites vs humaines (test)
kh = donnees.indices(D, "mus", "test", humaine=True)
za_h = Z("audio", X["audio"][D["mus_ia"][kh]])
c_a, c_t = C(za_h)[:, 21:], C(Z("texte", X["texte"][D["mus_it"][kh]]))[:, 21:]
va, vah = D["mus_va"][kh], D["mus_vah"][kh]
noter("b_va", {"n": len(kh), **{f"rho_{n}_{q}": rho(cc[vah[:, d], d], va[vah[:, d], d])
                                for d, n in enumerate("VA") for q, cc in [("audio", c_a), ("texte", c_t)]}})
# V/A humaine d'une musique vs V/A moyenne (surtout lexique) de ses 10 parfums voisins dans z
zpar = Z("texte", X["texte"][D["parf_it"]])
ok = ~np.isnan(D["parf_va"]).any(1)
v = torch.topk((za_h - za_h.mean(0)) @ (zpar[ok] - zpar[ok].mean(0)).T, 10, dim=1).indices.cpu().numpy()
moyv = D["parf_va"][ok][v].mean(1)
noter("b_voisins_va", {n: rho(moyv[vah[:, d], d], va[vah[:, d], d]) for d, n in enumerate("VA")})

# ------------------------------------------------- jeux d'éval humains : vecteurs audio d'éval
E, e_ids = donnees.lire_vecteurs("eval_audio_clap")
ze = Z("audio", E)
pos_e = {i: n for n, i in enumerate(e_ids)}
cibles = {i: json.load(open(f"{donnees.U}/eval/cibles/{i}.json")) for i in e_ids}

# ------------------------------------------------- (c) goût : z(audio) vs z(« sweet »...) contre les notes humaines
GOUTS = ["sweet", "bitter", "sour", "salty"]
mots = GOUTS + ["spicy"]
gabarits = ["{}", "a {} taste", "it tastes {}"]
zg = Z("texte", bge([g.format(m) for m in mots for g in gabarits], device))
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

# ------------------------------------------------- (d) Diatonic : familles prédites vs votes (exp. 2, 7 modes)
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
votes = np.array([[cibles[i][i]["target_family_votes"].get(f, 0) for f in FAM4] for i in modes], float)
votes /= votes.sum(1, keepdims=True)
z_modes = ze[[pos_e[i] for i in modes]]
fam_parf = D["parf_fam"]
voisins = np.argsort(-(z_modes @ zpar.T).cpu().numpy(), 1)[:, :50]
predictions = {"c": vers4(C(z_modes)[:, :21]),
               "vote_50_parfums": np.array([vers4(fam_parf[v] / fam_parf[v].sum(1, keepdims=True)).mean(0) for v in voisins])}
r = {"modes": [m.split("_")[-1] for m in modes], "votes": votes.round(3).tolist(), "toujours_floral_top1": int((votes.argmax(1) == 0).sum())}
vc = votes - votes.mean(0)
for nom, pred in predictions.items():
    pc = pred - pred.mean(0)  # centré : seules les différences entre modes comptent
    r[nom] = {"top1": int((pred.argmax(1) == votes.argmax(1)).sum()),
              "r_moyen": round(float(np.nanmean([pearsonr(pred[j], votes[j])[0] if pred[j].std() > 0 else np.nan
                                                       for j in range(len(modes))])), 3),
              "top1_centre": int((pc.argmax(1) == vc.argmax(1)).sum()), "r_centre": round(float(pearsonr(pc.ravel(), vc.ravel())[0]), 3)}
noter("d_diatonic", r)

# ------------------------------------------------- (e) Seeing Scent : z(audio) vs z(odeurs décrites par les participants)
modes = [i for i in e_ids if i.startswith("SEEINGSCENT-")]
textes = {i: [t for t in cibles[i][i]["target_texts"] if t.strip()] for i in modes}
tous = sorted({t for v in textes.values() for t in v})
zt = Z("texte", bge(tous, device))
pos_t = {t: n for n, t in enumerate(tous)}
za = ze[[pos_e[i] for i in modes]]
S = np.array([[(za[a] @ zt[[pos_t[t] for t in textes[j]]].T).mean().item() for j in modes] for a in range(len(modes))])
Sc = S - S.mean(0) - S.mean(1, keepdims=True) + S.mean()  # double centrage (biais de ligne et de colonne)
n = len(modes)
perms = [sum(Sc[i, q[i]] for i in range(n)) for q in itertools.permutations(range(n))]
bons = []  # par texte : l'audio le plus proche (z audio centrés sur les 7 modes) est-il le bon ?
for j, i in enumerate(modes):
    bons += list(((zt[[pos_t[t] for t in textes[i]]] @ (za - za.mean(0)).T).cpu().numpy()).argmax(1) == j)
noter("e_seeing_scent", {"top1_centre": int((Sc.argmax(1) == np.arange(n)).sum()),
                         "p_permutation": round(float(np.mean(np.array(perms) >= np.trace(Sc) - 1e-12)), 4),
                         "textes_bon_mode": round(float(np.mean(bons)), 3), "n_textes": len(bons), "hasard": round(1 / n, 3)})

# ------------------------------------------------- moyennes pour centrer pubs et Mesz (comme exporter.py)
t_ids = np.array(donnees.lire_vecteurs("texte_bge")[1])
moy = {typ: Z("texte", X["texte"][np.where(np.char.startswith(t_ids, pref))[0]]).mean(0)
       for pref, typ in [("PARFUM-", "parfum"), ("MATIERE-", "matiere")]}
k = donnees.indices(D, "mus", "train")
k = np.random.default_rng(0).choice(k, size=min(20000, len(k)), replace=False)
moy["audio"] = Z("audio", X["audio"][np.sort(D["mus_ia"][k])]).mean(0)


def sim_va(va_x, va_y):
    """Similarité par la V/A seule : - distance entre V/A standardisées dans chaque ensemble."""
    st = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
    a, b = st(va_x), st(va_y)
    return -np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))


# ------------------------------------------------- (f) pubs : parfum <-> chanson de sa pub
P = pd.read_csv(f"{donnees.RACINE}/data/pubs_parfums/paires.csv", keep_default_na=False)
c_ids = open(f"{donnees.RACINE}/data/pubs_parfums/clap_ids.txt").read().split()
P = P[P.chanson_id.isin(c_ids)].reset_index(drop=True)
chansons, parfums = sorted(P.chanson_id.unique()), sorted(P.id.unique())
P["ip"], P["ic"] = [parfums.index(i) for i in P.id], [chansons.index(c) for c in P.chanson_id]
A = np.load(f"{donnees.RACINE}/data/pubs_parfums/clap.npy")[[c_ids.index(c) for c in chansons]].astype(np.float32)
pos = {i: j for j, i in enumerate(t_ids)}
zp, zc = Z("texte", X["texte"][[pos[i] for i in parfums]]), Z("audio", A)
Sz = (centrer(zp, moy["parfum"]) @ centrer(zc, moy["audio"]).T).cpu().numpy()
Sva = sim_va(C(zp)[:, 21:23], C(zc)[:, 21:23])


def rangs(S):
    """Rang (0 = premier) de la bonne chanson pour chaque paire, et du bon parfum dans l'autre sens.
    Les autres bonnes réponses de la même requête ne comptent pas comme concurrentes."""
    bons_c, bons_p = P.groupby("ip").ic.apply(set).to_dict(), P.groupby("ic").ip.apply(set).to_dict()
    r_pc = [int((S[ip, [j for j in range(S.shape[1]) if j not in bons_c[ip]]] > S[ip, ic]).sum()) for ip, ic in zip(P.ip, P.ic)]
    r_cp = [int((S[[j for j in range(S.shape[0]) if j not in bons_p[ic]], ic] > S[ip, ic]).sum()) for ip, ic in zip(P.ip, P.ic)]
    return np.array(r_pc), np.array(r_cp)


def permutation(S, n_perm=10000):
    """p : on mélange les chansons entre les paires ; statistique = cosinus moyen des paires après double centrage."""
    Sc = S - S.mean(1, keepdims=True) - S.mean(0, keepdims=True) + S.mean()
    obs = Sc[P.ip, P.ic].mean()
    g = np.random.default_rng(0)
    nul = np.array([Sc[P.ip, g.permutation(P.ic.values)].mean() for _ in range(n_perm)])
    return float((1 + (nul >= obs).sum()) / (1 + n_perm))


r = {"n_paires": len(P), "n_parfums": len(parfums), "n_chansons": len(chansons)}
for nom, S in [("z", Sz), ("va_seule", Sva)]:
    r_pc, r_cp = rangs(S)
    r[nom] = {"parfum->chanson_rang_median": float(np.median(r_pc) + 1), "chanson->parfum_rang_median": float(np.median(r_cp) + 1),
              "parfum->chanson_rappel@5": round(float((r_pc < 5).mean()), 3), "p_permutation": round(permutation(S), 4)}
r["hasard_rang_median"] = (len(chansons) + 1) / 2
noter("f_pubs", r)

# ------------------------------------------------- (g) Mesz 2023 : improvisation -> arôme parmi 20
AROMES = {1: "orange blossom", 2: "cinnamon", 3: "cedar", 4: "vanilla", 5: "rosemary", 6: "benzoin", 8: "sandalwood",
          9: "Williams Ice Blue aftershave", 10: "mint", 11: "lemon", 12: "jasmine", 13: "lavender", 14: "neroli",
          15: "orange", 16: "smoke", 17: "green leaves", 18: "Ralph Lauren Polo eau de toilette", 19: "chocolate",
          20: "peach", 21: "plum"}  # le n° 7 est perdu
NUM = list(AROMES)
m_ids = open(f"{donnees.RACINE}/data/mesz/clap_ids.txt").read().split()  # <Pianiste>_<n° d'arôme>
lab = np.array([NUM.index(int(i.rsplit("_", 1)[1])) for i in m_ids])
pian = np.array([i.rsplit("_", 1)[0] for i in m_ids])
za = Z("audio", np.load(f"{donnees.RACINE}/data/mesz/clap.npy").astype(np.float32))
zt = Z("texte", bge([f"sensory: {AROMES[n]}" for n in NUM], device))
Sz = (centrer(za, moy["audio"]) @ centrer(zt, moy["matiere"]).T).cpu().numpy()
Sva = sim_va(C(za)[:, 21:23], C(zt)[:, 21:23])


def mesures(S, n_perm=10000):
    """S : improvisations x arômes. Rang du bon arôme (1 = premier) ; p par permutation des arômes entre les
    improvisations d'un même pianiste (rang moyen, et similarité doublement centrée) ; puis au niveau arôme
    (moyenne sur les 14 pianistes, permutation des 20 arômes)."""
    n = S.shape[1]
    Rg = 1 + (S[:, None, :] > S[:, :, None]).sum(-1)  # Rg[i, j] = rang de l'arôme j pour l'improvisation i
    idx = np.arange(len(S))
    r = Rg[idx, lab]
    Sc = S - S.mean(1, keepdims=True) - S.mean(0, keepdims=True) + S.mean()
    M = np.stack([S[lab == a].mean(0) for a in range(n)])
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
    return {"rang_moyen": round(float(r.mean()), 2), "top1": round(float((r == 1).mean()), 3), "top3": round(float((r <= 3).mean()), 3),
            "p_rang": float((1 + (np.array(nul_r) <= r.mean()).sum()) / (1 + n_perm)),
            "p_impro": float((1 + (np.array(nul_s) >= Sc[idx, lab].mean()).sum()) / (1 + n_perm)),
            "arome_rang_moyen": round(float((1 + (M > np.diag(M)[:, None]).sum(1)).mean()), 2),
            "p_arome": float((1 + (np.array(nul_m) >= np.diag(Mc).mean()).sum()) / (1 + n_perm))}


noter("g_mesz", {"hasard_rang_moyen": 10.5, "z": mesures(Sz), "va_seule": mesures(Sva)})

json.dump(R, open(f"{args.modele}/resultats.json", "w"), indent=1, ensure_ascii=False)
print("->", f"{args.modele}/resultats.json")
