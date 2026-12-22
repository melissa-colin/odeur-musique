"""Test du lien odeur -> musique sur les vraies paires de Mesz, Gorla & Zarzo 2023 (« The Music of Perfume ») :
14 pianistes improvisent pour 20 arômes (280 improvisations, rendues en piano par rendu.py).

Sur deepeirb, dans code/mesz/ (env odeur) :
  python tester.py test   -> resultats/mesz/test.json, tableaux .csv, matrice.png
  python tester.py plis   -> data/mesz/plis/{pianiste,arome}_<k>.npz (paires d'entraînement de chaque pli)
  python tester.py cv --quoi pianiste --motif <dossier>/pianiste_{k} --temoin <dossier>/temoin -> resultats/mesz/cv_pianiste.json

Côté odeur : « sensory: <nom anglais> » (a, principal), + 3 mots du panel (b), ou la fiche de unifie/ (c).
z texte centré par la moyenne des matières premières (parfum pour Polo en c) ; z audio centré par la moyenne de
20 000 musiques du train (comme requete.py, tester.py des pubs). c (V/A, familles) lu sur le z brut.
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{ICI}/../modele")
import donnees
from modele import charger_modele, choisir_gpu

B = donnees.RACINE
D = f"{B}/data/mesz"
SORTIE = f"{B}/resultats/mesz"
os.makedirs(SORTIE, exist_ok=True)
BGE = "BAAI/bge-base-en-v1.5"
N_PERM = 10000

# n° -> (nom espagnol, nom anglais, fiche unifie/ la plus proche ou None)
AROMES = {1: ("Azahar", "orange blossom", "MATIERE-orange-blossom"), 2: ("Canela", "cinnamon", "MATIERE-cinnamon"),
          3: ("Cedro", "cedar", "MATIERE-cedarwood"), 4: ("Vainilla", "vanilla", "MATIERE-vanilla"),
          5: ("Romero", "rosemary", "MATIERE-rosemary"), 6: ("Benjuí", "benzoin", "MATIERE-benzoin"),
          8: ("Sándalo", "sandalwood", "MATIERE-sandalwood"), 9: ("Ice Blue", "Williams Ice Blue aftershave", None),
          10: ("Menta", "mint", "MATIERE-mint"), 11: ("Limón", "lemon", "MATIERE-lemon"),
          12: ("Jazmín", "jasmine", "MATIERE-jasmine"), 13: ("Lavanda", "lavender", "MATIERE-lavender"),
          14: ("Neroli", "neroli", "MATIERE-neroli"), 15: ("Naranja", "orange", "MATIERE-orange"),
          16: ("Humo", "smoke", "MATIERE-smoke"), 17: ("Hojas Verdes", "green leaves", "MATIERE-green-leaves"),
          18: ("Polo", "Ralph Lauren Polo eau de toilette", "PARFUM-Ralph_Lauren_Polo_Eau_de_Toilette"),
          19: ("Chocolate", "chocolate", "MATIERE-chocolate"), 20: ("Durazno", "peach", "MATIERE-peach"),
          21: ("Ciruela", "plum", "MATIERE-plum")}
NUM = list(AROMES)
COLS = {"Familiaridad": "familiarite", "Intensidad": "intensite", "Agradabilidad": "agrement", "Sensualidad": "sensualite",
        "Floral": "floral", "Amaderado": "boise", "Especiado": "epice", "Frutal": "fruite",
        "Masculinidad (0) Feminidad (9)": "feminin", "Terroso": "terreux", "Seco-Dulce (-4/4)": "doux",
        "Fresco-Cálido (-4/4)": "chaud", "Relajación (0) Actividad (9)": "activite", "Herbáceo/Canforáceo": "herbace"}
# mots pour la version (b) : (si au-dessus de la moyenne des arômes, si en dessous). Pas d'agrément, d'activité ni de
# familiarité : ce sont des cibles (V/A) ou pas des descripteurs.
MOTS = {"floral": ("floral", None), "boise": ("woody", None), "epice": ("spicy", None), "fruite": ("fruity", None),
        "terreux": ("earthy", None), "herbace": ("herbal", None), "doux": ("sweet", "dry"), "chaud": ("warm", "fresh"),
        "feminin": ("feminine", "masculine"), "intensite": ("intense", "soft"), "sensualite": ("sensual", None)}
# familles prédites (c) <-> dimension du panel, signe attendu
FAM_PANEL = [("Floral", "floral", 1), ("Woody", "boise", 1), ("Spicy", "epice", 1), ("Fruity", "fruite", 1),
             ("Fresh", "chaud", -1), ("Earthy", "terreux", 1), ("Sweet", "doux", 1)]


def panel():
    p = pd.read_csv(f"{D}/Evaluaciones_aromas_2019_alineadas.csv", encoding="utf-8-sig").rename(columns=COLS)
    p = p.rename(columns={"Código aroma": "arome"})
    return p.groupby("arome")[list(COLS.values())].mean().loc[NUM]


def textes(P):
    """(a) nom seul ; (b) nom + les 3 dimensions du panel les plus marquées (écart à la moyenne des arômes)."""
    zs = (P - P.mean()) / P.std()
    a, b, mots_b = [], [], []
    for n in NUM:
        nom = AROMES[n][1]
        cand = []
        for col, (plus, moins) in MOTS.items():
            v = zs.loc[n, col]
            mot = plus if v > 0 else moins
            if mot:
                cand.append((abs(v), mot))
        mots = [m for _, m in sorted(cand, reverse=True)[:3]]
        a.append(f"sensory: {nom}")
        b.append(f"sensory: {nom}; {', '.join(mots)}")
        mots_b.append(", ".join(mots))
    return a, b, mots_b


def bge(t, device):
    """bge-base-en-v1.5 : CLS + normalisation, comme texte_bge.py / requete.py."""
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(BGE)
    enc = AutoModel.from_pretrained(BGE).to(device).eval()
    x = tok(t, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
    with torch.no_grad():
        return F.normalize(enc(**x).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()


def charger_audio():
    ids = open(f"{D}/clap_ids.txt").read().split()
    A = np.load(f"{D}/clap.npy").astype(np.float32)
    lab = np.array([NUM.index(int(i.rsplit("_", 1)[1])) for i in ids])
    pian = np.array([i.rsplit("_", 1)[0] for i in ids])
    return ids, A, lab, pian


@torch.no_grad()
def z_tout(dossier, E, A, device):
    """E = {nom de version: vecteurs bge des 20 arômes} -> z centrés, logits de c (z brut) ; + fiches unifie (c)."""
    mod, cfg = charger_modele(dossier, device)
    D_, X = donnees.charger()
    Z = lambda m, x: torch.cat([mod.encoder(m, torch.as_tensor(np.array(x[i:i + 8192]), device=device).float())
                                for i in range(0, len(x), 8192)])
    t_ids = np.array(donnees.lire_vecteurs("texte_bge")[1])
    moy = {}
    for pref, typ in [("PARFUM-", "parfum"), ("MATIERE-", "matiere")]:
        r = np.where(np.char.startswith(t_ids, pref))[0]
        moy[typ] = Z("texte", X["texte"][r]).mean(0)
    k = donnees.indices(D_, "mus", "train")
    k = np.random.default_rng(0).choice(k, size=min(20000, len(k)), replace=False)  # comme exporter_demo.py
    moy_audio = Z("audio", X["audio"][np.sort(D_["mus_ia"][k])]).mean(0)
    za = Z("audio", A)
    R = {"audio": (F.normalize(za - moy_audio, dim=-1).cpu().numpy(), mod.c(za).cpu().numpy())}
    for nom, e in E.items():
        z = Z("texte", e)
        R[nom] = (F.normalize(z - moy["matiere"], dim=-1).cpu().numpy(), mod.c(z).cpu().numpy())
    # (c) fiche unifie/ (z de nos données), centrée par la moyenne de son type ; Ice Blue : nom seul
    pos = {i: j for j, i in enumerate(t_ids)}
    zc, cc = R["a"][0].copy(), R["a"][1].copy()
    for j, n in enumerate(NUM):
        fiche = AROMES[n][2]
        if fiche:
            z = Z("texte", X["texte"][[pos[fiche]]])
            typ = "parfum" if fiche.startswith("PARFUM-") else "matiere"
            zc[j] = F.normalize(z - moy[typ], dim=-1).cpu().numpy()[0]
            cc[j] = mod.c(z).cpu().numpy()[0]
    R["c"] = (zc, cc)
    return R, cfg["familles"]


def sig(x):
    return 1 / (1 + np.exp(-x))


def sim_va(va_x, va_y):
    """Similarité par la V/A seule : - distance entre V/A standardisées dans chaque ensemble (comme les pubs)."""
    st = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
    a, b = st(va_x), st(va_y)
    return -np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))


def permuter(lab, pian, rng):
    """Mélange des étiquettes d'arômes entre les improvisations d'un même pianiste."""
    p = lab.copy()
    for q in np.unique(pian):
        i = np.where(pian == q)[0]
        p[i] = rng.permutation(lab[i])
    return p


def mesures(S, lab, pian):
    """S : 280 improvisations x 20 arômes. Rangs (1 = premier), top-1/3, permutations improvisation et arôme."""
    n = S.shape[1]
    Rg = 1 + (S[:, None, :] > S[:, :, None]).sum(-1)  # Rg[i, j] = rang de l'arôme j pour l'improvisation i
    idx = np.arange(len(S))
    r = Rg[idx, lab]
    Sc = S - S.mean(1, keepdims=True) - S.mean(0, keepdims=True) + S.mean()  # retire « improvisation / arôme proche de tout »
    M = np.stack([S[lab == a].mean(0) for a in range(n)])  # moyenne sur les 14 pianistes
    Mc = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    rM = 1 + (M > np.diag(M)[:, None]).sum(1)
    rng = np.random.default_rng(0)
    nul_r, nul_s, nul_m = [], [], []
    for _ in range(N_PERM):
        q = permuter(lab, pian, rng)
        nul_r.append(Rg[idx, q].mean())
        nul_s.append(Sc[idx, q].mean())
        nul_m.append(Mc[np.arange(n), rng.permutation(n)].mean())
    nul_r, nul_s, nul_m = map(np.array, (nul_r, nul_s, nul_m))
    return {"rang_moyen": round(float(r.mean()), 2), "centile": round(float(((r - 1) / (n - 1)).mean()), 3),
            "top1": round(float((r == 1).mean()), 3), "top3": round(float((r <= 3).mean()), 3),
            "p_rang": float((1 + (nul_r <= r.mean()).sum()) / (1 + N_PERM)),
            "p_impro": float((1 + (nul_s >= Sc[idx, lab].mean()).sum()) / (1 + N_PERM)),
            "arome_rang_moyen": round(float(rM.mean()), 2), "arome_top1": round(float((rM == 1).mean()), 3),
            "p_arome": float((1 + (nul_m >= np.diag(Mc).mean()).sum()) / (1 + N_PERM))}


def rho(x, y):
    r, p = spearmanr(x, y)
    return {"rho": round(float(r), 3), "p": round(float(p), 4)}


def test(dossiers):
    device = choisir_gpu()
    P = panel()
    ta, tb, mots_b = textes(P)
    E = {"a": bge(ta, device), "b": bge(tb, device)}
    ids, A, lab, pian = charger_audio()
    st = pd.read_csv(f"{D}/midi_stats.csv").set_index("id").loc[ids]
    print(f"{len(ids)} improvisations, {len(set(pian))} pianistes, {len(NUM)} arômes")
    R = {"n_improvisations": len(ids), "n_pianistes": len(set(pian)), "hasard": {"rang_moyen": 10.5, "centile": 0.5,
         "top1": 0.05, "top3": 0.15}, "textes_a": ta, "textes_b": tb}
    tableau, corr, aromes = [], [], None
    va_panel = P[["agrement", "activite"]].values
    for d in dossiers:
        nom = os.path.basename(os.path.normpath(d))
        Z, fam = z_tout(d, E, A, device)
        za, ca = Z["audio"]
        va_a = sig(ca[:, 21:23])
        va_t = sig(Z["a"][1][:, 21:23])
        S = {f"z ({v})": za @ Z[v][0].T for v in ["a", "b", "c"]}
        S["V/A (texte a)"] = sim_va(va_a, va_t)
        S["V/A (panel)"] = sim_va(va_a, va_panel)
        for cle, ref in [("V/A (texte a)", "z − V/A (texte a)"), ("V/A (panel)", "z − V/A (panel)")]:
            beta = np.polyfit(S[cle].ravel(), S["z (a)"].ravel(), 1)  # part du cosinus expliquée par la V/A
            S[ref] = S["z (a)"] - np.polyval(beta, S[cle])
        R[nom] = {"correlation_z_va": round(float(np.corrcoef(S["z (a)"].ravel(), S["V/A (texte a)"].ravel())[0, 1]), 3),
                  "cos_a_c": round(float((Z["a"][0] * Z["c"][0]).sum(1).mean()), 3),
                  "cos_a_b": round(float((Z["a"][0] * Z["b"][0]).sum(1).mean()), 3)}
        for k, s in S.items():
            for hubs in [False, True]:
                s2 = s - s.mean(0) if hubs else s  # hubs : retire le score moyen de chaque arôme sur les 280
                m = mesures(s2, lab, pian)
                R[nom][k + (" hubs" if hubs else "")] = m
                tableau.append({"modele": nom, "similarite": k, "hubs_retires": hubs, **m})
                print(nom, k, "hubs" if hubs else "", m, flush=True)
        # corrélations sur les moyennes par arôme (n = 20)
        moy = lambda x: np.array([x[lab == a].mean(0) for a in range(len(NUM))])
        va_am, ca_m = moy(va_a), moy(ca)
        ct = Z["a"][1]
        fi = {f: fam.index(f) for f, _, _ in FAM_PANEL}
        lignes = [("V audio", "agrement", +1, va_am[:, 0]), ("A audio", "activite", +1, va_am[:, 1]),
                  ("V texte (a)", "agrement", +1, va_t[:, 0]), ("A texte (a)", "activite", +1, va_t[:, 1])]
        lignes += [(f"{f} audio", col, s, ca_m[:, fi[f]]) for f, col, s in FAM_PANEL]
        lignes += [(f"{f} texte (a)", col, s, ct[:, fi[f]]) for f, col, s in FAM_PANEL]
        for x, col, s, v in lignes:
            corr.append({"modele": nom, "predit": x, "panel": col, "signe_attendu": s, **rho(v, P[col].values)})
        for x, v, w in [("V audio", va_am[:, 0], va_t[:, 0]), ("A audio", va_am[:, 1], va_t[:, 1])]:
            corr.append({"modele": nom, "predit": x, "panel": "même grandeur prédite du texte (a)", "signe_attendu": 1, **rho(v, w)})
        if aromes is None:  # tableau par arôme, modèle final
            Sa = S["z (a)"]
            Rg = 1 + (Sa[:, None, :] > Sa[:, :, None]).sum(-1)
            r = Rg[np.arange(len(Sa)), lab]
            aromes = pd.DataFrame({"n": NUM, "nom": [AROMES[n][0] for n in NUM], "anglais": [AROMES[n][1] for n in NUM],
                                   "fiche_unifie": [AROMES[n][2] or "" for n in NUM], "mots_panel_b": mots_b,
                                   "rang_moyen_impros_z_a": [round(r[lab == a].mean(), 2) for a in range(len(NUM))],
                                   "V_audio": va_am[:, 0].round(3), "A_audio": va_am[:, 1].round(3),
                                   "V_texte": va_t[:, 0].round(3), "A_texte": va_t[:, 1].round(3)})
            M = np.stack([Sa[lab == a].mean(0) for a in range(len(NUM))])
            np.save(f"{SORTIE}/matrice_{nom}.npy", M)
            figure(M, [AROMES[n][1] for n in NUM], f"{SORTIE}/matrice_{nom}.png", nom)
    # contrôle MIDI (article : plus frais = plus aigu), moyennes par arôme
    mid = st.assign(arome=[NUM[l] for l in lab]).groupby("arome")[["hauteur_moy", "notes_par_s", "velocite_moy",
                                                                    "duree_s", "n_notes"]].mean().loc[NUM]
    for x, col, s in [("hauteur_moy", "chaud", -1), ("notes_par_s", "activite", 1), ("velocite_moy", "intensite", 1),
                      ("hauteur_moy", "doux", 1)]:
        corr.append({"modele": "MIDI", "predit": x, "panel": col, "signe_attendu": s, **rho(mid[x].values, P[col].values)})
    R["correlations"] = corr
    pd.DataFrame(tableau).to_csv(f"{SORTIE}/rangs.csv", index=False)
    pd.DataFrame(corr).to_csv(f"{SORTIE}/correlations.csv", index=False)
    aromes = pd.concat([aromes, P.reset_index(drop=True).round(2), mid.reset_index(drop=True).round(2)], axis=1)
    aromes.to_csv(f"{SORTIE}/aromes.csv", index=False)
    json.dump(R, open(f"{SORTIE}/test.json", "w"), indent=1, ensure_ascii=False)
    print(pd.DataFrame(corr).to_string())


def figure(M, noms, chemin, titre):
    """Matrice arôme de l'improvisation x arôme du texte : cosinus moyen (14 pianistes), moyennes de ligne et de
    colonne retirées. Diagonale encadrée = bon arôme."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    Mc = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
    v = np.abs(Mc).max()
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(Mc, cmap=cmap, vmin=-v, vmax=v)
    for i in range(len(M)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, lw=1.2, ec="#222222"))
    ax.set_xticks(range(len(noms)), [n[:16] for n in noms], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(noms)), [n[:16] for n in noms], fontsize=8)
    ax.set_xlabel("arôme (texte « sensory: <nom> », branche texte)")
    ax.set_ylabel("arôme de l'improvisation (audio, moyenne sur 14 pianistes)")
    ax.set_title(f"Mesz 2023, {titre} : cosinus z moyen, doublement centré", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="cosinus centré")
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)


def plis():
    """Paires d'entraînement (CLAP improvisation, bge du texte (a) de l'arôme) de chaque pli :
    un pianiste tenu à part (14 plis), ou un arôme tenu à part (20 plis)."""
    device = choisir_gpu()
    ta, _, _ = textes(panel())
    E = bge(ta, device)
    ids, A, lab, pian = charger_audio()
    os.makedirs(f"{D}/plis", exist_ok=True)
    groupes = {"pianiste": (pian, sorted(set(pian))), "arome": (lab, list(range(len(NUM))))}
    for quoi, (g, valeurs) in groupes.items():
        for k, v in enumerate(valeurs):
            tr = np.where(g != v)[0]
            np.savez(f"{D}/plis/{quoi}_{k}.npz", clap=A[tr], texte=E[lab[tr]], parfum=lab[tr], chanson=tr)
        print(quoi, len(valeurs), "plis")


def cv(quoi, motif, temoin, base):
    """Rangs des improvisations tenues à part, avec le modèle réglé sans elles ; comparés au départ et au témoin."""
    device = choisir_gpu()
    ta, _, _ = textes(panel())
    E = {"a": bge(ta, device)}
    ids, A, lab, pian = charger_audio()
    g, valeurs = (pian, sorted(set(pian))) if quoi == "pianiste" else (lab, list(range(len(NUM))))
    R = {}
    for nom, dossier in [("depart", lambda k: base), ("temoin", lambda k: temoin), ("regle", lambda k: motif.format(k=k))]:
        S = np.zeros((len(ids), len(NUM)), np.float32)
        cache = {}
        for k, v in enumerate(valeurs):
            d = dossier(k)
            if d not in cache:
                Z, _ = z_tout(d, E, A, device)
                cache[d] = Z["audio"][0] @ Z["a"][0].T
            S[g == v] = cache[d][g == v]
        Rg = 1 + (S[:, None, :] > S[:, :, None]).sum(-1)
        r = Rg[np.arange(len(S)), lab]
        R[nom] = {"rang_moyen": round(float(r.mean()), 2), "centile": round(float(((r - 1) / 19).mean()), 3),
                  "top1": round(float((r == 1).mean()), 3), "top3": round(float((r <= 3).mean()), 3)}
        print(quoi, nom, R[nom], flush=True)
    json.dump(R, open(f"{SORTIE}/cv_{quoi}.json", "w"), indent=1, ensure_ascii=False)


def coherence():
    """Repère sans texte : les improvisations d'un même arôme se ressemblent-elles d'un pianiste à l'autre ?
    Plus proche centroïde (CLAP centré sur les 280, ou z audio du modèle final), un pianiste tenu à part."""
    device = choisir_gpu()
    ids, A, lab, pian = charger_audio()
    R = {}
    mod, _ = charger_modele(f"{B}/resultats/modele_final", device)
    with torch.no_grad():
        za = mod.encoder("audio", torch.as_tensor(A, device=device)).cpu().numpy()
    st = pd.read_csv(f"{D}/midi_stats.csv").set_index("id").loc[ids]
    midi = st[["hauteur_moy", "hauteur_et", "velocite_moy", "notes_par_s", "duree_s"]].values.astype(np.float32)
    midi = (midi - midi.mean(0)) / midi.std(0)
    par_pianiste = lambda X: X - np.stack([X[pian == q].mean(0) for q in pian])  # retire le style du pianiste
    for nom, X in [("clap", A), ("z_audio", za), ("midi", midi), ("clap_par_pianiste", par_pianiste(A)),
                   ("z_audio_par_pianiste", par_pianiste(za)), ("midi_par_pianiste", par_pianiste(midi))]:
        X = X - X.mean(0)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        r = []
        for q in sorted(set(pian)):
            tr, te = pian != q, pian == q
            C = np.stack([X[tr & (lab == a)].mean(0) for a in range(len(NUM))])
            S = X[te] @ C.T
            r += list(1 + (S > S[np.arange(len(S)), lab[te]][:, None]).sum(1))
        r = np.array(r)
        R[nom] = {"rang_moyen": round(float(r.mean()), 2), "top1": round(float((r == 1).mean()), 3),
                  "top3": round(float((r <= 3).mean()), 3)}
        print(nom, R[nom])
    json.dump(R, open(f"{SORTIE}/coherence.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["test", "plis", "cv", "coherence"])
    ap.add_argument("--modele", nargs="*", default=[f"{B}/resultats/modele_final", f"{B}/resultats/modele/po_l03_g1"])
    ap.add_argument("--quoi", choices=["pianiste", "arome"], default="pianiste")
    ap.add_argument("--motif")
    ap.add_argument("--temoin")
    ap.add_argument("--base", default=f"{B}/resultats/modele_final")
    a = ap.parse_args()
    if a.action == "test":
        test(a.modele)
    elif a.action == "plis":
        plis()
    elif a.action == "coherence":
        coherence()
    else:
        cv(a.quoi, a.motif, a.temoin, a.base)
