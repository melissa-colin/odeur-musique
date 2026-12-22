"""Évaluation d'un modèle entraîné : test (split de index.csv) + jeux d'éval humains.

  nice -n 19 /data1/mcolin006/conda/bin/conda run -n odeur python evaluer.py --modele ../../resultats/modele/base
Écrit <modele>/resultats.json et <modele>/rapport.md.
"""
import json
import argparse
import itertools
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, pearsonr

import donnees
from modele import charger_modele, choisir_gpu

p = argparse.ArgumentParser()
p.add_argument("--modele", default=f"{donnees.RACINE}/resultats/modele/base")
p.add_argument("--n_candidats", type=int, default=1000)
p.add_argument("--split", default="test", choices=["val", "test"], help="val : pour choisir un réglage (écrit resultats_val.json)")
args = p.parse_args()
suffixe = "" if args.split == "test" else f"_{args.split}"

torch.set_num_threads(8)
device = choisir_gpu()
mod, cfg = charger_modele(args.modele, device)
D, X = donnees.charger()
FAM = donnees.ACCORDS
avec_va = cfg["n_c"] == 23
R = {"modele": args.modele, "config": {k: cfg.get(k) for k in ["lam", "sans_va", "sans_molecules", "part_jmc", "meilleure_epoque"]}}
md = [f"# Évaluation de `{args.modele}`", "", f"Config : {R['config']}", ""]


@torch.no_grad()
def Z(m, x, bloc=8192):
    """z (normalisés) pour un tableau de vecteurs gelés, par blocs."""
    return torch.cat([mod.encoder(m, torch.as_tensor(np.array(x[i:i + bloc]), device=device).float())
                      for i in range(0, len(x), bloc)])


@torch.no_grad()
def C(z):
    return torch.sigmoid(mod.c(z))


def lignes(m, rangs):
    """Lignes demandées du tableau de vecteurs gelés de la modalité m."""
    return X[m][np.asarray(rangs)]


def rho(a, b):
    r = spearmanr(a, b)[0] if len(a) > 2 else float("nan")
    return round(float(r), 3)


rng = np.random.default_rng(0)
test = donnees.indices(D, "mus", args.split)

# ------------------------------------------------- (a) retrouver le texte depuis l'audio
k = rng.choice(test, size=min(args.n_candidats, len(test)), replace=False)
za = Z("audio", lignes("audio", D["mus_ia"][k]))
zt = Z("texte", lignes("texte", D["mus_it"][k]))
S = (za @ zt.T).cpu().numpy()
rang = (S > np.diag(S)[:, None]).sum(1)  # 0 = le bon texte est le premier
rang_t = (S.T > np.diag(S)[:, None]).sum(1)
R["a_retrouver_texte"] = {"n_candidats": len(k), "rappel@1": float(np.mean(rang < 1)), "rappel@10": float(np.mean(rang < 10)),
                          "rang_median": float(np.median(rang) + 1), "texte_vers_audio_rappel@10": float(np.mean(rang_t < 10)),
                          "hasard_rappel@1": 1 / len(k), "hasard_rappel@10": 10 / len(k)}
md += ["## (a) Retrouver le texte d'une musique depuis son audio (test)", "",
       f"{len(k)} paires de test tirées ; pour chaque audio, on classe les {len(k)} textes par cosinus dans z.", "",
       "| rappel@1 | rappel@10 | rang médian | texte → audio rappel@10 | hasard @1 / @10 |", "|---|---|---|---|---|",
       f"| {R['a_retrouver_texte']['rappel@1']:.3f} | {R['a_retrouver_texte']['rappel@10']:.3f} | {R['a_retrouver_texte']['rang_median']:.0f} "
       f"| {R['a_retrouver_texte']['texte_vers_audio_rappel@10']:.3f} | {1 / len(k):.3f} / {10 / len(k):.3f} |", ""]

# rappel@10 par source : jusqu'à 200 audios de la source, classés parmi 1000 textes de test
# (leurs textes + des textes de test pris au hasard), pour que toutes les sources aient la même difficulté
src_test = np.array([i.split("-")[0] for i in D["mus_id"][test]])
R["a_par_source"] = {}
md += ["Rappel@10 par source (≤ 200 audios de la source, parmi 1000 textes de test) :", "",
       "| source | n | rappel@10 |", "|---|---|---|"]
for s in sorted(set(src_test)):
    q = test[src_test == s]
    if len(q) < 30:
        continue
    q = rng.choice(q, size=min(200, len(q)), replace=False)
    autres = rng.choice(np.setdiff1d(test, q), size=args.n_candidats - len(q), replace=False)
    cand = np.concatenate([q, autres])
    Sq = (Z("audio", lignes("audio", D["mus_ia"][q])) @ Z("texte", lignes("texte", D["mus_it"][cand])).T).cpu().numpy()
    r10 = float(np.mean((Sq > Sq[np.arange(len(q)), np.arange(len(q))][:, None]).sum(1) < 10))
    R["a_par_source"][s] = {"n": len(q), "rappel@10": round(r10, 3)}
    md.append(f"| {s} | {len(q)} | {r10:.3f} |")
md.append("")

# ------------------------------------------------- (b) V/A prédites depuis l'audio vs V/A humaines (test)
md += ["## (b) Valence / arousal prédites depuis l'audio vs humaines (test, Spearman)", ""]
if avec_va:
    k = donnees.indices(D, "mus", args.split, humaine=True)
    c_a = C(Z("audio", lignes("audio", D["mus_ia"][k]))).cpu().numpy()[:, 21:]
    c_t = C(Z("texte", lignes("texte", D["mus_it"][k]))).cpu().numpy()[:, 21:]
    va, vah = D["mus_va"][k], D["mus_vah"][k]
    src = np.array([i.split("-")[0] for i in D["mus_id"][k]])
    R["b_va"] = {}
    md += ["| source | n | ρ V (audio) | ρ A (audio) | ρ V (texte) | ρ A (texte) |", "|---|---|---|---|---|---|"]
    for s in ["tout"] + sorted(set(src)):
        ok = np.ones(len(k), bool) if s == "tout" else src == s
        r = {"n": int(ok.sum())}
        for d, nom in enumerate(["V", "A"]):
            o = ok & vah[:, d]
            r[f"rho_{nom}_audio"] = rho(c_a[o, d], va[o, d])
            r[f"rho_{nom}_texte"] = rho(c_t[o, d], va[o, d])
        R["b_va"][s] = r
        md.append(f"| {s} | {r['n']} | {r['rho_V_audio']} | {r['rho_A_audio']} | {r['rho_V_texte']} | {r['rho_A_texte']} |")
    md.append("")
else:
    md += ["(modèle sans V/A : non calculé)", ""]

# ------------------------------------------------- éval humaine : vecteurs audio d'éval
E, e_ids = donnees.lire_vecteurs("eval_audio_clap")
ze = Z("audio", E)
pos_e = {i: n for n, i in enumerate(e_ids)}
cibles = {i: json.load(open(f"{donnees.U}/eval/cibles/{i}.json")) for i in e_ids}

# vecteurs des parfums (tous les textes PARFUM) et des molécules, pour les voisins
t_ids = np.array(donnees.lire_vecteurs("texte_bge")[1])
rp = np.where(np.char.startswith(t_ids, "PARFUM-"))[0]
zp = Z("texte", lignes("texte", rp))
if "mol" in cfg["modalites"]:
    rm, m_ids = np.arange(len(D["mol_id"])), D["mol_id"]
    zm = Z("mol", lignes("mol", D["mol_im"]))
else:  # sans molécules : on passe par le texte des molécules
    rm = np.where(np.char.startswith(t_ids, "MOL-"))[0]
    m_ids = t_ids[rm]
    zm = Z("texte", lignes("texte", rm))

# ------------------------------------------------- (c) Diatonic : familles prédites vs votes (exp. 2)
VERS_4 = {"Floral": "Floral", "Powdery": "Floral", "Fruity": "Floral",
          "Fresh": "Fresh", "Citrus": "Fresh", "Green": "Fresh", "Aquatic": "Fresh", "Fougère": "Fresh",
          "Oriental": "Oriental", "Spicy": "Oriental", "Sweet": "Oriental", "Gourmand": "Oriental",
          "Resinous": "Oriental", "Creamy": "Oriental", "Animal": "Oriental",
          "Woody": "Woody", "Earthy": "Woody", "Chypre": "Woody", "Leathery": "Woody", "Smoky": "Woody"}
FAM4 = ["Floral", "Fresh", "Oriental", "Woody"]
M4 = np.zeros((21, 4))  # matrice 21 familles -> 4 (Synthetic ignoré), même table que le test sans entraînement
for i, f in enumerate(FAM):
    if f in VERS_4:
        M4[i, FAM4.index(VERS_4[f])] = 1


def vers4(p21):
    v = p21 @ M4
    return v / v.sum(-1, keepdims=True)


modes = [i for i in e_ids if i.startswith("DIATONIC-exp2_")]
votes = np.array([[cibles[i][i]["target_family_votes"].get(f, 0) for f in FAM4] for i in modes], float)
votes /= votes.sum(1, keepdims=True)
fam_parf = D["parf_fam"]
a_priori = vers4(fam_parf / fam_parf.sum(1, keepdims=True)).mean(0)
pred_c = vers4(C(ze[[pos_e[i] for i in modes]]).cpu().numpy()[:, :21])
# variante : vote des 50 parfums (avec familles) les plus proches dans z
zpf = Z("texte", lignes("texte", D["parf_it"]))
sim = (ze[[pos_e[i] for i in modes]] @ zpf.T).cpu().numpy()
vois = np.argsort(-sim, 1)[:, :50]
pred_v = np.array([vers4(fam_parf[v] / fam_parf[v].sum(1, keepdims=True)).mean(0) for v in vois])
R["c_diatonic"] = {"modes": [m.split("_")[-1] for m in modes], "votes": votes.round(3).tolist()}
md += ["## (c) Diatonic : familles prédites depuis l'audio vs votes (exp. 2, 7 modes)", "",
       "21 familles de c → 4 familles (même table que le test sans entraînement), comparées aux votes.", "",
       "| prédiction | top-1 juste | r de Pearson moyen par mode |", "|---|---|---|"]
for nom, P in [("c (branche interprétable)", pred_c), ("vote des 50 parfums voisins dans z", pred_v),
               ("a priori (répartition des parfums)", np.tile(a_priori, (len(modes), 1))),
               ("toujours Floral", np.tile([1, 0, 0, 0.], (len(modes), 1)))]:
    top = int((P.argmax(1) == votes.argmax(1)).sum())
    r = float(np.nanmean([pearsonr(P[j], votes[j])[0] if P[j].std() > 0 else np.nan for j in range(len(modes))]))
    R["c_diatonic"][nom] = {"top1": top, "r_moyen": round(r, 3), "prediction": P.round(3).tolist()}
    md.append(f"| {nom} | {top}/{len(modes)} | {r:+.2f} |")
# version centrée : on retire la moyenne sur les 7 modes (des prédictions et des votes) ; on regarde
# seulement si c varie d'un mode à l'autre dans le même sens que les votes (le biais global ne compte plus)
vc = votes - votes.mean(0)
md += ["", "Centré sur les 7 modes (différences entre modes seulement) :", "",
       "| prédiction | écart-type entre modes | top-1 centré | r centré (28 valeurs) |", "|---|---|---|---|"]
for nom, P in [("c (branche interprétable)", pred_c), ("vote des 50 parfums voisins dans z", pred_v)]:
    pc = P - P.mean(0)
    top = int((pc.argmax(1) == vc.argmax(1)).sum())
    r = float(pearsonr(pc.ravel(), vc.ravel())[0])
    R["c_diatonic"][nom] |= {"ecart_type_modes": round(float(P.std(0).mean()), 4), "top1_centre": top, "r_centre": round(r, 3)}
    md.append(f"| {nom} | {P.std(0).mean():.3f} | {top}/{len(modes)} | {r:+.2f} |")
md += ["", "| mode | votes (Floral/Fresh/Oriental/Woody) | c |", "|---|---|---|"]
md += [f"| {m.split('_')[-1]} | {' / '.join(f'{x:.2f}' for x in votes[j])} | {' / '.join(f'{x:.2f}' for x in pred_c[j])} |"
       for j, m in enumerate(modes)]
md.append("")

# ------------------------------------------------- (d) Seeing Scent : z(audio) vs z(textes libres d'odeurs)
modes_s = [i for i in e_ids if i.startswith("SEEINGSCENT-")]
textes = {i: [t for t in cibles[i][i]["target_texts"] if t.strip()] for i in modes_s}
tous = sorted({t for v in textes.values() for t in v})
zs_t = Z("texte", donnees.encoder_textes(tous))
pos_t = {t: n for n, t in enumerate(tous)}
za_s = ze[[pos_e[i] for i in modes_s]]
S = np.array([[(za_s[a] @ zs_t[[pos_t[t] for t in textes[j]]].T).mean().item() for j in modes_s]
              for a in range(len(modes_s))])
Sc = S - S.mean(0) - S.mean(1, keepdims=True) + S.mean()  # double centrage (biais de ligne / colonne)
n = len(modes_s)
diag = np.trace(Sc)
perms = [sum(Sc[i, q[i]] for i in range(n)) for q in itertools.permutations(range(n))]
p_val = float(np.mean(np.array(perms) >= diag - 1e-12))
# par texte : l'audio le plus proche (z audio centrés sur les 7 modes) est-il le bon ?
za_c = za_s - za_s.mean(0)
bons = []
for j, i in enumerate(modes_s):
    s = (zs_t[[pos_t[t] for t in textes[i]]] @ za_c.T).cpu().numpy()
    bons += list(s.argmax(1) == j)
R["d_seeing_scent"] = {"modes": [m.split("-")[-1] for m in modes_s], "S": S.round(4).tolist(),
                       "diag_moins_hors_diag": float(np.diag(S).mean() - S[~np.eye(n, dtype=bool)].mean()),
                       "top1_lignes_centre": int((Sc.argmax(1) == np.arange(n)).sum()), "p_permutation": p_val,
                       "par_texte_bon_mode": float(np.mean(bons)), "n_textes": len(bons), "hasard_par_texte": 1 / n}
d = R["d_seeing_scent"]
md += ["## (d) Seeing Scent in Sound : z de l'audio vs z des odeurs décrites par les participants", "",
       f"S[i,j] = cosinus moyen entre z(audio du mode i) et z(textes du mode j). Double centrage de S avant le top-1.", "",
       f"- diagonale − hors diagonale (brut) : {d['diag_moins_hors_diag']:+.4f}",
       f"- top-1 (S centré, par audio) : {d['top1_lignes_centre']}/{n} ; p de permutation (somme de la diagonale) : {p_val:.3f}",
       f"- par texte ({len(bons)} textes) : bon mode le plus proche {d['par_texte_bon_mode']:.3f} (hasard {1 / n:.3f})", ""]

# ------------------------------------------------- (e) goût : z(audio) vs z(« sweet » ...) contre notes humaines
GOUTS = ["sweet", "bitter", "sour", "salty"]
mots = GOUTS + ["spicy"]
gabarits = ["{}", "a {} taste", "it tastes {}"]
zg = Z("texte", donnees.encoder_textes([g.format(m) for m in mots for g in gabarits]))
zg = torch.nn.functional.normalize(zg.view(len(mots), len(gabarits), -1).mean(1), dim=-1)
cles = {"taste_affect": "target_{}_pct", "sonic_seasoning": "target_{}", "crosscultural_taste": "target_{}"}
rows = []
for i in e_ids:
    for membre in cibles[i].values():
        if membre.get("dataset") in cles:
            cible = {m: membre.get(cles[membre["dataset"]].format("hot" if m == "spicy" else m)) for m in mots}
            rows.append({"id": i, "dataset": membre["dataset"]} | cible)
G = pd.DataFrame(rows).drop_duplicates(["id", "dataset"])
simg = (ze @ zg.T).cpu().numpy()
simg[:, :4] -= simg[:, :4].mean(1, keepdims=True)  # préférence relative entre les 4 goûts de base
R["e_gout"] = {}
md += ["## (e) Goût : similarité z(audio) – z(« sweet / bitter / sour / salty / spicy ») vs notes humaines", "",
       "Similarité centrée par extrait sur les 4 goûts de base (préférence relative). Spearman sur les extraits ; "
       "top-1 = le goût le plus proche est le goût le mieux noté (hasard ≈ 0,25).", "",
       "| jeu | n | " + " | ".join(f"ρ {m}" for m in mots) + " | top-1 |", "|---|---|" + "---|" * (len(mots) + 1)]
for ds, g in G.groupby("dataset"):
    s = simg[[pos_e[i] for i in g.id]]
    r = {"n": len(g)}
    for j, m in enumerate(mots):
        ok = g[m].notna().values
        r[m] = rho(s[ok, j], g[m].values[ok].astype(float)) if ok.sum() > 2 else None
    cible4 = g[GOUTS].values.astype(float)
    ok = ~np.isnan(cible4).any(1)
    r["top1"] = round(float((s[ok, :4].argmax(1) == cible4[ok].argmax(1)).mean()), 3)
    R["e_gout"][ds] = r
    md.append(f"| {ds} | {r['n']} | " + " | ".join(str(r[m]) for m in mots) + f" | {r['top1']} |")
md.append("")

# ------------------------------------------------- (f) exemples + hubs
md += ["## (f) Exemples : 10 musiques de test, odeurs les plus proches", "",
       "Voisins dans z avec centrage (on retire le z moyen des audios et celui des parfums / molécules, "
       "conseil du test sans entraînement contre les « hubs ») ; voisins dans c = distance entre les 23 nombres.", ""]
k1000 = rng.choice(test, size=min(1000, len(test)), replace=False)
za1 = Z("audio", lignes("audio", D["mus_ia"][k1000]))
moy_a, moy_p, moy_m = za1.mean(0), zp.mean(0), zm.mean(0)
hubs = {}
for nom, (a, b) in {"brut": (za1, zp), "centre": (za1 - moy_a, zp - moy_p)}.items():
    v = torch.topk(a @ b.T, 5, dim=1).indices.flatten().cpu().numpy()
    cnt = np.bincount(v)
    hubs[nom] = {"parfums_distincts_top5": int((cnt > 0).sum()), "part_top10": round(float(np.sort(cnt)[-10:].sum() / len(v)), 3)}
R["f_hubs"] = hubs
md += [f"Hubs (1000 musiques de test, 5 voisins parfums) : brut {hubs['brut']} ; centré {hubs['centre']}", ""]
ex = rng.choice(donnees.indices(D, "mus", args.split, humaine=True) if avec_va else test, size=10, replace=False)
z10 = Z("audio", lignes("audio", D["mus_ia"][ex]))
c10 = C(z10)
cp_all = C(zp)
R["f_exemples"] = []
for j, k in enumerate(ex):
    i = D["mus_id"][k]
    c = c10[j].cpu().numpy()
    top_f = [(FAM[f], round(float(c[f]), 2)) for f in np.argsort(-c[:21])[:3]]
    vp = torch.topk((z10[j] - moy_a) @ (zp - moy_p).T, 5).indices.cpu().numpy()
    vm = torch.topk((z10[j] - moy_a) @ (zm - moy_m).T, 5).indices.cpu().numpy()
    vc = torch.topk(-((cp_all - c10[j]) ** 2).sum(1), 5).indices.cpu().numpy()
    e = {"id": i, "texte": donnees.lire_texte(i), "familles_c": top_f,
         "va_pred": [round(float(x), 2) for x in c[21:]] if avec_va else None,
         "va_humaine": [round(float(x), 2) for x in D["mus_va"][k]],
         "parfums_z": [(t_ids[rp[v]], donnees.lire_familles(t_ids[rp[v]])) for v in vp],
         "molecules_z": [(m_ids[v], donnees.lire_texte(m_ids[v], 60)) for v in vm],
         "parfums_c": [(t_ids[rp[v]], donnees.lire_familles(t_ids[rp[v]])) for v in vc]}
    R["f_exemples"].append(e)
    md += [f"### {i}", "", f"> {e['texte']}", "",
           f"- c : {', '.join(f'{a} {b}' for a, b in top_f)}" + (f" ; V/A prédites {e['va_pred']} (humaines {e['va_humaine']})" if avec_va else ""),
           "- parfums proches (z) : " + " ; ".join(f"{a.removeprefix('PARFUM-')} [{', '.join(b)}]" for a, b in e["parfums_z"]),
           "- molécules proches (z) : " + " ; ".join(f"{a} ({b})" for a, b in e["molecules_z"]),
           "- parfums proches (c) : " + " ; ".join(f"{a.removeprefix('PARFUM-')} [{', '.join(b)}]" for a, b in e["parfums_c"]), ""]

# ------------------------------------------------- (g) toutes les modalités (test)
from scipy.stats import rankdata


def auc(score, y):
    """AUC (Mann-Whitney) des bits : score réel, y 0/1."""
    r = rankdata(score)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


@torch.no_grad()
def dec(m, z):
    return mod.decoder(m, z)


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())


torch.set_grad_enabled(False)
G = {}
md += ["## (g) Toutes les modalités (test)", ""]
# molécule <-> texte de la molécule
ktm = donnees.indices(D, "mol", args.split)
xm = torch.as_tensor(np.array(lignes("mol", D["mol_im"][ktm])), device=device).float() if "mol" in cfg["modalites"] else None
tm = torch.as_tensor(np.array(lignes("texte", D["mol_it"][ktm])), device=device).float()
if xm is not None:
    zmo, ztm = mod.encoder("mol", xm), mod.encoder("texte", tm)
    S = (zmo @ ztm.T).cpu().numpy()
    rg, rgt = (S > np.diag(S)[:, None]).sum(1), (S.T > np.diag(S)[:, None]).sum(1)
    G["mol_texte"] = {"n_candidats": len(ktm), "rappel@1": float(np.mean(rg < 1)), "rappel@10": float(np.mean(rg < 10)),
                      "texte_vers_mol_rappel@10": float(np.mean(rgt < 10)), "hasard_rappel@10": 10 / len(ktm)}
    md += [f"Molécule → texte ({len(ktm)} molécules de test, chacune parmi les {len(ktm)} textes) : rappel@1 "
           f"{G['mol_texte']['rappel@1']:.3f}, rappel@10 {G['mol_texte']['rappel@10']:.3f} (texte → molécule "
           f"{G['mol_texte']['texte_vers_mol_rappel@10']:.3f}) ; hasard @10 {10 / len(ktm):.3f}", ""]
    pc = f"{args.modele}/pertes.csv"
    lig = pd.read_csv(pc).set_index("epoque").loc[cfg["meilleure_epoque"]]
    G["nce_mol_val"], G["nce_mol_train"] = float(lig["val_nce_mol"]), float(lig["train_nce_mol"])
    md += [f"NCE molécule à la meilleure époque : train {G['nce_mol_train']:.2f}, val {G['nce_mol_val']:.2f}", ""]

# musique -> odeurs voisines : la V/A humaine de la musique est-elle corrélée à la V/A moyenne de ses 10 voisins ?
kh = donnees.indices(D, "mus", args.split, humaine=True)
zq = {"audio": Z("audio", lignes("audio", D["mus_ia"][kh])), "texte": Z("texte", lignes("texte", D["mus_it"][kh]))}
zpar = Z("texte", lignes("texte", D["parf_it"]))
cands = {"parfums": (zpar, D["parf_va"])}
if xm is not None:
    cands["molécules"] = (Z("mol", lignes("mol", D["mol_im"])), D["mol_va"])
G["voisins_va"] = {}
md += ["Musique → 10 odeurs voisines (z centrés) : Spearman entre la V/A humaine de la musique et la V/A moyenne "
       f"(surtout lexique) de ses voisins ({len(kh)} musiques de test ; hasard ≈ 0).", "",
       "| requête | odeurs | ρ V | ρ A |", "|---|---|---|---|"]
for q, zqq in zq.items():
    for nom, (zc, vac) in cands.items():
        ok = ~np.isnan(vac).any(1)
        zc2 = zc[ok] - zc[ok].mean(0)
        v = torch.topk((zqq - zqq.mean(0)) @ zc2.T, 10, dim=1).indices.cpu().numpy()
        moyv = vac[ok][v].mean(1)
        r = {d: rho(moyv[D["mus_vah"][kh][:, j], j], D["mus_va"][kh][D["mus_vah"][kh][:, j], j]) for j, d in enumerate("VA")}
        G["voisins_va"][f"{q}->{nom}"] = r
        md.append(f"| {q} | {nom} | {r['V']} | {r['A']} |")
md.append("")

# reconstructions (propres et croisées), sur 2000 paires musique de test et toutes les molécules de test
k2 = rng.choice(test, size=min(2000, len(test)), replace=False)
xa = torch.as_tensor(np.array(lignes("audio", D["mus_ia"][k2])), device=device).float()
xt = torch.as_tensor(np.array(lignes("texte", D["mus_it"][k2])), device=device).float()
za2, zt2 = mod.encoder("audio", xa), mod.encoder("texte", xt)
ktr = np.sort(rng.choice(donnees.indices(D, "mus", "train"), size=20000, replace=False))
moy_a_tr = torch.as_tensor(np.array(lignes("audio", D["mus_ia"][ktr])), device=device).float().mean(0)
moy_t_tr = torch.as_tensor(np.array(lignes("texte", D["mus_it"][ktr])), device=device).float().mean(0)
# cosinus brut, et cosinus « centré » (après retrait du vecteur moyen du train : 0 = pas mieux que la moyenne)
cc = lambda a, b, m: (cos(a, b), cos(a - m, b - m))
G["reconstruction"] = {
    "audio->audio (cos)": cc(dec("audio", za2), xa, moy_a_tr), "texte->texte (cos)": cc(dec("texte", zt2), xt, moy_t_tr),
    "texte->audio (cos)": cc(dec("audio", zt2), xa, moy_a_tr), "audio->texte (cos)": cc(dec("texte", za2), xt, moy_t_tr),
    "repère vecteur moyen CLAP (cos)": cc(moy_a_tr.expand_as(xa), xa, moy_a_tr)}
if xm is not None:
    y = xm.cpu().numpy().ravel().astype(int)
    pm, ptm = torch.sigmoid(dec("mol", zmo)), torch.sigmoid(dec("mol", ztm))
    f1 = lambda p: float(2 * ((p > 0.5) & (xm > 0)).sum() / ((p > 0.5).sum() + (xm > 0).sum()))
    ktrm = donnees.indices(D, "mol", "train")
    freq = torch.as_tensor(np.array(lignes("mol", D["mol_im"][ktrm])), device=device).float().mean(0)
    moy_tm = torch.as_tensor(np.array(lignes("texte", D["mol_it"][ktrm])), device=device).float().mean(0)
    G["reconstruction"] |= {
        "mol->mol (AUC / F1 bits)": (auc(pm.cpu().numpy().ravel(), y), f1(pm)),
        "texte->mol (AUC / F1 bits)": (auc(ptm.cpu().numpy().ravel(), y), f1(ptm)),
        "repère fréquence des bits (AUC / F1)": (auc(freq.expand_as(xm).cpu().numpy().ravel(), y), f1(freq.expand_as(xm))),
        "texte mol->texte mol (cos)": cc(dec("texte", ztm), tm, moy_tm), "mol->texte (cos)": cc(dec("texte", zmo), tm, moy_tm)}
md += ["Reconstructions (test). Cosinus : brut / centré (vecteur moyen du train retiré des deux côtés : 0 = pas mieux "
       "que la moyenne). Bits de Morgan : AUC (hasard 0,5) / F1 au seuil 0,5.", "",
       "| décodage | valeur |", "|---|---|"] + [f"| {a} | {b[0]:.3f} / {b[1]:.3f} |" for a, b in G["reconstruction"].items()] + [""]
R["g_modalites"] = G

# ------------------------------------------------- (h) odeur -> musique (le sens de la démo)
# odeurs du split (z texte ; Morgan pour les molécules, comme la démo), musiques du split (z audio) ; z centrés par type
idx = pd.read_csv(f"{donnees.U}/index.csv", keep_default_na=False, usecols=["id", "split"])
split_de = dict(zip(idx.id, idx.split))
t_split = np.array([split_de.get(i, "") for i in t_ids])
kmu = donnees.indices(D, "mus", args.split)
zmu = Z("audio", lignes("audio", D["mus_ia"][kmu]))
zmu = torch.nn.functional.normalize(zmu - zmu.mean(0), dim=-1)
kvh = D["mus_vah"][kmu, 0]  # musiques à V/A humaine : candidates pour le ρ
H = {"cos_top5": {}}
od_z, od_va = [], []
for pref, typ in [("PARFUM-", "parfum"), ("MATIERE-", "matiere"), ("ODEUR-", "odeur"), ("MOL-", "molecule")]:
    if typ == "molecule" and xm is not None:
        r = donnees.indices(D, "mol", args.split)
        zo, ids_o = Z("mol", lignes("mol", D["mol_im"][r])), D["mol_id"][r]
    else:
        r = np.where(np.char.startswith(t_ids, pref) & (t_split == args.split))[0]
        zo, ids_o = Z("texte", lignes("texte", r)), t_ids[r]
    zo = torch.nn.functional.normalize(zo - zo.mean(0), dim=-1)
    H["cos_top5"][typ] = round(float(torch.topk(zo @ zmu.T, 5, dim=1).values.mean()), 4)
    od_z.append(zo)
    od_va.append(np.array([donnees.lire_va(i)[:2] for i in ids_o], dtype=float))
zo = torch.cat(od_z)
H["cos_top5"]["tout"] = round(float(torch.topk(zo @ zmu.T, 5, dim=1).values.mean()), 4)
# ρ : V/A d'un parfum (lexique) vs V/A humaine moyenne de ses 10 musiques voisines (parmi celles à V/A humaine)
ok = ~np.isnan(od_va[0]).any(1)
v = torch.topk(od_z[0][ok] @ zmu[kvh].T, 10, dim=1).indices.cpu().numpy()
moyv = D["mus_va"][kmu][kvh][v].mean(1)
H["rho_va_parfum_vers_musique"] = {d: rho(moyv[:, j], od_va[0][ok, j]) for j, d in enumerate("VA")}
H["n_odeurs"], H["n_musiques"], H["n_musiques_va_humaine"] = int(len(zo)), int(len(kmu)), int(kvh.sum())
R["h_odeur_musique"] = H
md += ["## (h) Odeur → musique (sens de la démo)", "",
       f"Odeurs et musiques du split {args.split}, z centrés par type. Cosinus moyen des 5 musiques les plus proches "
       f"de chaque odeur ({H['n_odeurs']} odeurs, {H['n_musiques']} musiques) : {H['cos_top5']}", "",
       f"ρ entre la V/A d'un parfum et la V/A humaine moyenne de ses 10 musiques voisines ({H['n_musiques_va_humaine']} "
       f"musiques à V/A humaine) : V {H['rho_va_parfum_vers_musique']['V']}, A {H['rho_va_parfum_vers_musique']['A']} (hasard ≈ 0)", ""]

json.dump(R, open(f"{args.modele}/resultats{suffixe}.json", "w"), indent=1, ensure_ascii=False, default=str)
open(f"{args.modele}/rapport{suffixe}.md", "w").write("\n".join(md))
print("\n".join(md[:60]))
print("->", f"{args.modele}/resultats{suffixe}.json", f"{args.modele}/rapport{suffixe}.md")
