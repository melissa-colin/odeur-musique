"""Construit data/derived/odeurs.parquet : parfums Parfumo + UNE ligne par molécule (clé = CID PubChem).

Molécules : union de GoodScents, Leffingwell et des jeux Pyrfume (data/odeurs/pyrfume/<nom>/) qui donnent des mots
d'odeur (arctander_1960, aromadb, flavordb, flavornet, ifra_2019, sigma_2014, sharma_2021a, dravnieks_1985,
keller_2016) ou des notes d'agrément humaines (keller_2016, arshamian_2022, ma_2021, snitz_2019).
Parfums : la fiche ne contient QUE les notes (tête/cœur/fond) ; les familles (accords) sont la cible et restent
uniquement dans accords22 / accords_vec.
Fiche au même format que côté musique (common.build_fiche) ; V/A lexique NRC VAD sur les descripteurs, valence
remplacée par la valence humaine quand elle existe (va_source=annot).
v3 : sources parfum ajoutées (odeurs_extra.py : perfume-dataset, doevent, Scento, Luckyscent, perfume_occasion,
fusionnées par marque + nom normalisés), matières premières Scento, odeurs nommées Moss 2016 / Dejou 2026 ;
colonne fiche_entree = fiche sans V/A (entrée texte, sans cible).
Écrit aussi derived/exemples_odeurs.json (2 exemples + comptes par source, pour les slides).
"""
from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from common import DATA, DERIVED, build_fiche, clean_tag, dedup, extract_emotions, lexicon_va, short_caption
import odeurs_extra as X

O = DATA / "odeurs"
P = O / "pyrfume"

# Seuils (cf. notes.md) : moyennes sur les sujets, échelle 0-100.
DRAVNIEKS_MIN_APP = 20.0  # « percent applicability » ≥ 20 : ~5 % des couples (stimulus, descripteur), ~4,6 mots/stimulus
KELLER_MIN_MEAN = 10.0    # note moyenne (0 si non coché) ≥ 10 : ~10 % des couples, ~2,2 mots/molécule

WORD_SOURCES = ["goodscents", "leffingwell", "arctander_1960", "aromadb", "flavordb", "flavornet", "ifra_2019",
                "sigma_2014", "sharma_2021a", "dravnieks_1985", "keller_2016"]
VAL_SOURCES = ["keller_2016", "snitz_2019", "ma_2021", "arshamian_2022"]


def split_list(x) -> list[str]:
    if not isinstance(x, str):
        return []
    return [t.strip() for t in x.split(",") if t.strip()]


def split_semi(x) -> list[str]:
    if not isinstance(x, str):
        return []
    return [t.strip() for t in re.split(r"[;,]", x) if t.strip()]


# ---------------------------------------------------------------------------
# Parfumo
# ---------------------------------------------------------------------------
def parfumo():
    d = pd.read_csv(O / "parfumo/parfumo_data_clean.csv")
    d = d.drop_duplicates("URL")
    accords_all = sorted({a for s in d.Main_Accords.dropna() for a in split_list(s)} - {"Main Accords"})
    rows = []
    n_empty = 0
    for r in d.itertuples(index=False):
        acc = [a for a in split_list(r.Main_Accords) if a != "Main Accords"]  # 'Main Accords' = artefact de scraping
        notes = split_list(r.Top_Notes) + split_list(r.Middle_Notes) + split_list(r.Base_Notes)
        if not acc and not notes:
            n_empty += 1
            continue
        slug = str(r.URL).rstrip("/").split("/Perfumes/", 1)[-1]
        desc = dedup(n.lower() for n in notes)  # PAS les accords : ce sont les cibles
        rows.append(dict(
            id=f"parfumo:{slug}", source="parfumo", name=f"{r.Name} ({r.Brand})",
            descriptors=desc, descriptors_by_source=json.dumps({"parfumo": desc} if desc else {}),
            sources=["parfumo"], n_sources=1, accords22=list(acc),
            accords_vec=[1.0 if a in acc else 0.0 for a in accords_all],
            top_notes=split_list(r.Top_Notes), middle_notes=split_list(r.Middle_Notes),
            base_notes=split_list(r.Base_Notes), text="",
            rating=float(r.Rating_Value) if pd.notna(r.Rating_Value) else math.nan,
            rating_count=float(r.Rating_Count) if pd.notna(r.Rating_Count) else math.nan,
            pf_brand=str(r.Brand), pf_name=str(r.Name), url=r.URL,
        ))
    df = pd.DataFrame(rows)
    acc_low = {a.lower() for a in accords_all}
    n_same = int(df.descriptors.map(lambda ds: any(x in acc_low for x in ds)).sum())
    print(f"[parfumo] {len(df)} parfums gardés, {n_empty} sans accord ni note écartés ; {len(accords_all)} accords ; "
          f"{int((df.descriptors.map(len) == 0).sum())} sans note (fiche vide) ; "
          f"{n_same} ont une note dont le nom est aussi un nom d'accord")
    return df, accords_all


# ---------------------------------------------------------------------------
# Molécules : mots par source -> dict cid -> {words, text}
# ---------------------------------------------------------------------------
def mol_info(name: str) -> pd.DataFrame:
    """molecules.csv Pyrfume -> CID, name, smiles."""
    f = O / name / "molecules.csv" if name in ("goodscents", "leffingwell") else P / name / "molecules.csv"
    m = pd.read_csv(f)
    smi = "IsomericSMILES" if "IsomericSMILES" in m.columns else "CanonicalSMILES"
    nm = "name" if "name" in m.columns else "OdorName"
    iu = "IUPACName" if "IUPACName" in m.columns else nm
    m = m[["CID", nm, smi, iu]].set_axis(["CID", "name", "smiles", "iupac"], axis=1).dropna(subset=["CID"])
    m["CID"] = m.CID.astype("int64")
    return m.drop_duplicates("CID")


def _add(out, cid, words, text=""):
    e = out.setdefault(int(cid), {"words": [], "text": []})
    e["words"].extend(words)
    if isinstance(text, str) and text.strip():
        e["text"].append(text.strip())


def _report(name, out, n_rows, extra=""):
    nw = sum(1 for e in out.values() if e["words"])
    print(f"[{name}] {n_rows} lignes -> {len(out)} CID ({nw} avec ≥ 1 mot){extra}")


def w_goodscents():
    b = pd.read_csv(O / "goodscents/behavior.csv")
    s = pd.read_csv(O / "goodscents/stimuli.csv").drop_duplicates("Stimulus").set_index("Stimulus")
    out, miss = {}, 0
    for r in b.itertuples(index=False):
        desc = split_semi(r.Descriptors) if isinstance(r.Descriptors, str) else []
        if r.Stimulus not in s.index or pd.isna(s.at[r.Stimulus, "CID"]):
            miss += 1
            continue
        if desc:
            _add(out, s.at[r.Stimulus, "CID"], desc)
    _report("goodscents", out, len(b), f", {miss} stimulus (CAS) sans CID")
    return out


def w_leffingwell():
    b = pd.read_csv(O / "leffingwell/behavior.csv")
    cols = [c for c in b.columns if c != "Stimulus"]
    mat = b[cols].to_numpy()
    out = {}
    for i, st in enumerate(b.Stimulus):
        desc = [cols[j] for j in np.nonzero(mat[i])[0]]
        if desc:
            _add(out, st, desc)
    _report("leffingwell", out, len(b), f", dont {sum(1 for c in out if c < 0)} id négatifs (pas de CID PubChem)")
    return out


def w_arctander():
    st = pd.read_csv(P / "arctander_1960/stimuli.csv").set_index("Stimulus")
    lab = pd.read_csv(P / "arctander_1960/behavior_1_sparse.csv").set_index("Stimulus").Labels
    des = pd.read_csv(P / "arctander_1960/behavior_2.csv").set_index("Stimulus").Description
    out = {}
    for stim, cid in st.new_CID.items():
        words = split_semi(lab.get(stim))
        text = des.get(stim)
        if pd.isna(cid) or (not words and not isinstance(text, str)):
            continue
        _add(out, cid, words, text)
    _report("arctander_1960", out, len(st), f", {sum(1 for e in out.values() if e['text'])} avec texte")
    return out


def _simple(name, col, sep_list=False):
    b = pd.read_csv(P / name / "behavior.csv")
    st = pd.read_csv(P / name / "stimuli.csv")
    cidcol = "CID" if "CID" in st.columns else None
    smap = dict(zip(st.Stimulus, st[cidcol])) if cidcol else {}
    out, miss = {}, 0
    for stim, v in zip(b.Stimulus, b[col]):
        cid = smap.get(stim, None) if cidcol else stim
        if cid is None or pd.isna(cid) or float(cid) <= 0:
            miss += 1
            continue
        words = (ast.literal_eval(v) if isinstance(v, str) else []) if sep_list else split_semi(v)
        if words:
            _add(out, int(float(cid)), words)
    _report(name, out, len(b), f", {miss} stimulus sans CID" if miss else "")
    return out


def w_aromadb():
    return _simple("aromadb", "Filtered Descriptors")


def w_flavordb():
    return _simple("flavordb", "Odor Percepts")  # seulement (pas Flavor*, pas Modifiers)


def w_flavornet():
    return _simple("flavornet", "Descriptors")


def w_sharma():
    return _simple("sharma_2021a", "Decriptors")  # sic, sans Modifiers (intensité : mild, sharp…)


def w_sigma():
    # Stimulus > 0 = CID ; Stimulus < 0 = produit identifié seulement par CAS (pas de CID) -> écarté
    return _simple("sigma_2014", "descriptors", sep_list=True)


def w_ifra():
    b = pd.read_csv(P / "ifra_2019/behavior.csv")
    out = {}
    for r in b.itertuples(index=False):
        words = [w for w in (r[1], r[2], r[3]) if isinstance(w, str) and w.strip()]
        if words:
            _add(out, r.Stimulus, words)
    _report("ifra_2019", out, len(b))
    return out


def dravnieks_label(lab: str) -> list[str]:
    """'SHARP, PUNGENT, ACID' -> sharp, pungent, acid ; parenthèses, 'etc.' et 'other than …' retirés."""
    lab = re.sub(r"\(.*?\)", " ", lab.lower()).replace("etc.", " ")
    parts = [re.sub(r"\s+", " ", p).strip() for p in lab.split(",")]
    return [p for p in parts if p and not p.startswith("other than")]


def w_dravnieks():
    b = pd.read_csv(P / "dravnieks_1985/behavior_1.csv", index_col=0)
    st = pd.read_csv(P / "dravnieks_1985/stimuli.csv", index_col=0)
    st = st[st.CID.notna()]
    # une concentration par CID : 'high' si elle existe
    st = st.assign(o=(st.Conc != "high").astype(int)).sort_values("o").drop_duplicates("CID")
    out = {}
    for stim, cid in st.CID.items():
        row = b.loc[stim]
        row = row[row >= DRAVNIEKS_MIN_APP].sort_values(ascending=False)
        words = [w for lab in row.index for w in dravnieks_label(lab)]
        if words:
            _add(out, cid, words)
    _report("dravnieks_1985", out, len(b), f" (seuil applicabilité ≥ {DRAVNIEKS_MIN_APP:g} ; "
            f"{int(pd.read_csv(P / 'dravnieks_1985/stimuli.csv').CID.isna().sum())} stimulus sans CID)")
    return out


# ---------------------------------------------------------------------------
# Keller 2016 : mots + agrément + intensité
# ---------------------------------------------------------------------------
def keller():
    """Concentration la plus forte de chaque molécule (87,6 % des essais « je sens quelque chose » contre 62,5 %
    pour la faible) ; seuls les essais où le sujet sent quelque chose comptent."""
    k = pd.read_csv(P / "keller_2016/behavior.csv", usecols=["Stimulus", "Subject", "MeasurementValue", "Value"],
                    low_memory=False)
    st = pd.read_csv(P / "keller_2016/stimuli.csv", dtype={"CIDs": str})
    # 2 stimulus ont un CAS au lieu d'un CID dans stimuli.csv (main.r ne corrige que molecules.csv)
    cas2cid = pd.read_csv(P / "keller_2016/molecules.csv").dropna(subset=["CID"]).set_index("CAS").CID
    st["CIDs"] = st.CIDs.map(lambda x: int(cas2cid[x]) if x in cas2cid.index else int(x))
    hi =st.loc[st.groupby("CIDs").Concentration.idxmax(), ["Stimulus", "CIDs"]]
    k = k[k.Stimulus.isin(hi.Stimulus)]
    smell = k[(k.MeasurementValue == "CAN OR CAN'T SMELL") & (k.Value == "I smell something")]
    ok = smell[["Stimulus", "Subject"]].drop_duplicates()
    k = k.merge(ok, on=["Stimulus", "Subject"])
    k["v"] = pd.to_numeric(k.Value, errors="coerce")
    meta = {"CAN OR CAN'T SMELL", "KNOW OR DON'T KNOW THE SMELL", "THE ODOR IS:", "HOW STRONG IS THE SMELL?",
            "HOW PLEASANT IS THE SMELL?", "HOW FAMILIAR IS THE SMELL?"}
    d = k[~k.MeasurementValue.isin(meta)].copy()
    d["v"] = d.v.fillna(0)  # descripteur non coché = 0
    mm = d.groupby(["Stimulus", "MeasurementValue"]).v.mean().unstack()
    s2c = dict(zip(hi.Stimulus, hi.CIDs.astype("int64")))
    out = {}
    for stim, row in mm.iterrows():
        row = row[row >= KELLER_MIN_MEAN].sort_values(ascending=False)
        words = [w.strip() for lab in row.index for w in lab.lower().split("/")]
        out[s2c[stim]] = {"words": words, "text": []}
    pl = k[k.MeasurementValue == "HOW PLEASANT IS THE SMELL?"].groupby("Stimulus").v.mean() / 100
    it = k[k.MeasurementValue == "HOW STRONG IS THE SMELL?"].groupby("Stimulus").v.mean() / 100
    val = pd.DataFrame({"CID": [s2c[s] for s in pl.index], "valence": pl.values,
                        "intensity": it.reindex(pl.index).values})
    _report("keller_2016", out, len(hi), f" (seuil note moyenne ≥ {KELLER_MIN_MEAN:g}) ; {len(val)} notes d'agrément")
    return out, val


# ---------------------------------------------------------------------------
# Notes d'agrément humaines -> [0,1]
# ---------------------------------------------------------------------------
def v_snitz():
    """SmellSpace + groupe contrôle ; échelles visuelles 1-100 (quelques 101) -> (x-1)/99, bornée. Mélanges exclus
    (ils n'ont pas de CID dans stimuli.csv)."""
    b = pd.concat([pd.read_csv(P / "snitz_2019/behavior_1.csv"), pd.read_csv(P / "snitz_2019/behavior_2.csv")])
    st = pd.read_csv(P / "snitz_2019/stimuli.csv")
    b = b.merge(st, on="Stimulus")
    g = b.groupby("CID").agg(valence=("Pleasant", "mean"), intensity=("WeakStrong", "mean")).reset_index()
    g[["valence", "intensity"]] = ((g[["valence", "intensity"]] - 1) / 99).clip(0, 1)
    print(f"[snitz_2019] {b.Stimulus.nunique()} odeurs pures -> {len(g)} CID")
    return g


def v_ma():
    """Composants seuls : PA/PB (agrément de A et B notés séparément, 0-10) et IA/IB (intensité) ; PAB/IAB (mélange)
    ignorés."""
    b = pd.read_csv(P / "ma_2021/behavior.csv")
    a = b[["Stimulus A", "PA", "IA"]].set_axis(["CID", "p", "i"], axis=1)
    bb = b[["Stimulus B", "PB", "IB"]].set_axis(["CID", "p", "i"], axis=1)
    g = pd.concat([a, bb]).groupby("CID").agg(valence=("p", "mean"), intensity=("i", "mean")).reset_index()
    g[["valence", "intensity"]] /= 10
    print(f"[ma_2021] {len(g)} composants")
    return g


def v_arshamian():
    """Rangs d'agrément 1 (le plus agréable) à 10 entre les 10 mêmes odeurs (behavior_1 : 283 sujets de 9 cultures,
    behavior_3 : labo Mainland, 2 répétitions) -> (10 - rang moyen) / 9. Intensité : rangs de behavior_2 (1 = la
    plus intense) -> même transformation. Échelle RELATIVE à ces 10 odeurs."""
    b1 = pd.read_csv(P / "arshamian_2022/behavior_1.csv")[["Stimulus", "Ranking"]]
    b3 = pd.read_csv(P / "arshamian_2022/behavior_3.csv")
    b3 = pd.concat([b3[["Stimulus", "Rep1"]].set_axis(["Stimulus", "Ranking"], axis=1),
                    b3[["Stimulus", "Rep2"]].set_axis(["Stimulus", "Ranking"], axis=1)])
    r = pd.concat([b1, b3]).groupby("Stimulus").Ranking.mean()
    b2 = pd.read_csv(P / "arshamian_2022/behavior_2.csv").drop(columns="ParticipantID")
    ir = pd.concat([pd.DataFrame({"CID": b2[c], "rank": int(c.split()[-1])}) for c in b2.columns])
    ir = ir.groupby("CID")["rank"].mean()
    g = pd.DataFrame({"CID": r.index.astype("int64"), "valence": (10 - r.values) / 9,
                      "intensity": ((10 - ir.reindex(r.index)) / 9).values})
    print(f"[arshamian_2022] {len(g)} odeurs")
    return g


# ---------------------------------------------------------------------------
# Assemblage molécules
# ---------------------------------------------------------------------------
def molecules():
    words = {
        "goodscents": w_goodscents(), "leffingwell": w_leffingwell(), "arctander_1960": w_arctander(),
        "aromadb": w_aromadb(), "flavordb": w_flavordb(), "flavornet": w_flavornet(), "ifra_2019": w_ifra(),
        "sigma_2014": w_sigma(), "sharma_2021a": w_sharma(), "dravnieks_1985": w_dravnieks(),
    }
    kw, kval = keller()
    words["keller_2016"] = kw
    vals = {"keller_2016": kval, "snitz_2019": v_snitz(), "ma_2021": v_ma(), "arshamian_2022": v_arshamian()}

    # noms / SMILES : premier non vide dans l'ordre des sources
    # nom : premier nom usuel qui n'est pas un numéro CAS, sinon nom chimique Arctander, sinon IUPAC, sinon CAS
    cand = defaultdict(lambda: {"name": [], "smiles": [], "iupac": []})
    for src in WORD_SOURCES + ["snitz_2019", "ma_2021", "arshamian_2022"]:
        for r in mol_info(src).itertuples(index=False):
            for k in ("name", "smiles", "iupac"):
                v = getattr(r, k)
                if isinstance(v, str) and v.strip():
                    cand[int(r.CID)][k].append(v.strip())
    arct = pd.read_csv(P / "arctander_1960/stimuli.csv")
    arct_name = {int(c): n.lower() for c, n in zip(arct.new_CID, arct.ChemicalName) if isinstance(n, str)}
    is_cas = re.compile(r"^\d{2,7}-\d{2}-\d$").match
    info = {}
    for cid, c in cand.items():
        good = [x for x in c["name"] if not is_cas(x)]
        if good:
            name = good[0]
        elif cid in arct_name:
            name = arct_name[cid]
        else:
            name = (c["iupac"] or c["name"] or [""])[0]
        info[cid] = {"name": name, "smiles": (c["smiles"] or [""])[0]}
    for cid, nm in arct_name.items():
        info.setdefault(cid, {"name": nm, "smiles": ""})

    vdict = defaultdict(dict)
    for src, g in vals.items():
        for r in g.itertuples(index=False):
            vdict[int(r.CID)][src] = (float(r.valence), float(r.intensity))

    cids = sorted(set().union(*[set(w) for w in words.values()], set(vdict)))
    rows = []
    for cid in cids:
        by_src, texts = {}, []
        for src in WORD_SOURCES:
            e = words[src].get(cid)
            if e is None:
                continue
            ws = dedup(e["words"])
            if ws:
                by_src[src] = ws
            texts += e["text"]
        cnt = Counter(w for ws in by_src.values() for w in ws)
        first = {}
        for ws in by_src.values():
            for w in ws:
                first.setdefault(w, len(first))
        desc = sorted(cnt, key=lambda w: (-cnt[w], first[w]))  # consensus entre sources d'abord
        v = vdict.get(cid, {})
        srcs = [s for s in WORD_SOURCES if s in by_src or (cid in words[s] and words[s][cid]["text"])]
        srcs += [s for s in VAL_SOURCES if s in v and s not in srcs]
        vh = [x[0] for x in v.values() if not math.isnan(x[0])]
        ih = [(s, x[1]) for s, x in v.items() if not math.isnan(x[1])]
        inf = info.get(cid, {"name": "", "smiles": ""})
        rows.append(dict(
            id=f"mol:{cid}", source="molecule", cid=cid, name=inf["name"], smiles=inf["smiles"],
            descriptors=desc, descriptors_by_source=json.dumps(by_src, ensure_ascii=False),
            text=" ".join(dedup_texts(texts)), sources=srcs, n_sources=len(srcs),
            valence_human=float(np.mean(vh)) if vh else math.nan,
            valence_human_source="+".join(s for s in v if not math.isnan(v[s][0])),
            valence_human_by_source=json.dumps({s: round(x[0], 4) for s, x in v.items()}),
            intensity_human=float(np.mean([x for _, x in ih])) if ih else math.nan,
            intensity_human_source="+".join(s for s, _ in ih),
            accords22=[], accords_vec=[], top_notes=[], middle_notes=[], base_notes=[],
            rating=math.nan, rating_count=math.nan,
        ))
    df = pd.DataFrame(rows)
    print(f"[molécules] {len(df)} CID ({int((df.cid < 0).sum())} id négatifs Leffingwell sans CID PubChem), "
          f"{int((df.descriptors.map(len) > 0).sum())} avec ≥ 1 mot, {int(df.valence_human.notna().sum())} avec "
          f"valence humaine, {int((df.text != '').sum())} avec texte")
    return df, words, vals


def dedup_texts(texts):
    out, seen = [], set()
    for t in texts:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


# ---------------------------------------------------------------------------
# Fiches
# ---------------------------------------------------------------------------
def _list(x):
    return list(x) if isinstance(x, (list, tuple, np.ndarray)) else []


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """fiche = format v2 (sensoriel + émotion + V/A) ; fiche_entree = même chose SANS V/A et sans les mots
    d'humeur qui ne viennent que des règles perfume-dataset (fonction des accords = cible). Les familles ne
    sont jamais dans aucune des deux."""
    fiches, entrees, vs, as_, srcs, emos = [], [], [], [], [], []
    for r in df.itertuples(index=False):
        desc = list(r.descriptors)
        cap = short_caption(r.text) if r.text else ""
        annot = dedup(_list(r.emotion_words_annot))
        emo = dedup(annot + extract_emotions(desc + ([cap] if cap else [])))
        hors = set(_list(r.emotion_words_hors_entree))
        sens = [x for x in desc if x not in set(emo)]
        v, a, n = lexicon_va(", ".join(desc) + " " + cap)
        src = "lexique" if n else "none"
        vh = getattr(r, "valence_human", math.nan)
        if vh is not None and not (isinstance(vh, float) and math.isnan(vh)):
            v, src = vh, "annot"  # arousal : reste lexique (l'intensité n'est PAS de l'arousal)
        fiches.append(build_fiche(sens, cap, emo, v, a, max_tags=20))
        entrees.append(build_fiche(sens, cap, [e for e in emo if e not in hors], math.nan, math.nan, max_tags=20))
        vs.append(v)
        as_.append(a)
        srcs.append(src)
        emos.append(emo)
    df = df.copy()
    df["emotion_words"] = emos
    df["valence"] = np.array(vs, dtype=float)
    df["arousal"] = np.array(as_, dtype=float)
    df["va_source"] = srcs
    df["fiche"] = fiches
    df["fiche_entree"] = entrees
    df["fiche_vide"] = df.descriptors.map(len).eq(0) & df.text.fillna("").eq("")
    return df


# ---------------------------------------------------------------------------
# Exemples pour les slides
# ---------------------------------------------------------------------------
def exemples(df: pd.DataFrame, words: dict, vals: dict) -> dict:
    mol = df[df.source == "molecule"].set_index("cid")
    base = set(words["goodscents"]) | set(words["leffingwell"])
    out = {}
    p = df[(df.source == "parfumo") & (df.descriptors.map(len) > 0)]
    ex = p[p.rating_count.fillna(0) >= 50].sample(2, random_state=0)
    out["parfumo"] = dict(
        n_items=int((df.source == "parfumo").sum()), n_avec_mots=len(p), n_en_plus_vs_goodscents_leffingwell=None,
        n_mots_distincts=len({w for ds in p.descriptors for w in ds}),
        remarque="parfums (pas de molécule) ; mots = notes tête/cœur/fond ; accords = cible, hors fiche",
        exemples=[dict(name=r.name, mots=list(r.descriptors), accords_cible=list(r.accords22), fiche=r.fiche)
                  for r in ex.itertuples(index=False)])
    for src in WORD_SOURCES + ["snitz_2019", "ma_2021", "arshamian_2022"]:
        cids = set(words.get(src, {})) | (set(vals[src].CID.astype(int)) if src in vals else set())
        sub = mol.loc[sorted(cids)]
        bys = sub.descriptors_by_source.map(json.loads)
        w_src = bys.map(lambda d: d.get(src, []))
        has_w = w_src.map(len) > 0
        nice = w_src.map(lambda ws: len(ws) >= 2 and "odorless" not in ws)  # exemples parlants pour les slides
        pool = sub[nice] if nice.any() else (sub[has_w] if has_w.any() else sub)
        if src == "arctander_1960":
            pool = sub[nice & (sub.text != "")]
        ex = pool.sample(min(2, len(pool)), random_state=1)
        items = []
        for cid, r in ex.iterrows():
            e = dict(cid=int(cid), name=r["name"], smiles=r.smiles, mots=w_src[cid])
            if src == "arctander_1960" and words[src][cid]["text"]:
                e["texte"] = " ".join(words[src][cid]["text"])
            vs = json.loads(r.valence_human_by_source)
            if src in vs:
                e["valence_humaine"] = vs[src]
            e["fiche"] = r.fiche
            items.append(e)
        out[src] = dict(n_items=len(cids), n_avec_mots=int(has_w.sum()),
                        n_en_plus_vs_goodscents_leffingwell=None if src in ("goodscents", "leffingwell")
                        else len(cids - base),
                        n_mots_distincts=len({w for ws in w_src for w in ws}),
                        n_valence_humaine=int(len(vals[src])) if src in vals else 0,
                        exemples=items)
    return out


def exemples_extra(df: pd.DataFrame) -> dict:
    out = {}
    for src in ["perfume_dataset", "scento", "kaggle_luckyscent", "doevent_perfume", "perfume_occasion",
                "scento_matieres", "moss2016", "dejou2026"]:
        if src == "scento_matieres":
            sub = df[df.type == "matiere"]
        else:
            sub = df[df.sources.map(lambda s: src in s) & (df.type != "matiere")]
        bys = sub.descriptors_by_source.map(json.loads).map(lambda d: d.get(src, []))
        pool = sub[(sub.text != "") | (bys.map(len) > 0)]
        ex = (pool if len(pool) else sub).sample(min(2, len(sub)), random_state=0)
        cols = [c for c in ("name", "sources", "descriptors", "text", "emotion_words", "accords22", "famille_doevent",
                            "sousfamille_doevent", "famille_scento", "famille_matiere_scento", "occasion",
                            "valence_human", "fiche_entree") if c in ex.columns]
        items = []
        for _, r in ex.iterrows():
            e = {}
            for c in cols:
                v = r[c]
                if isinstance(v, np.ndarray):
                    v = v.tolist()
                if isinstance(v, float) and math.isnan(v):
                    continue
                if c == "text" and isinstance(v, str):
                    v = v[:400]
                e[c] = v
            items.append(e)
        out[src] = dict(n_items=len(sub), n_avec_mots=int((bys.map(len) > 0).sum()),
                        n_en_plus_vs_goodscents_leffingwell=None, n_mots_distincts=len({w for ws in bys for w in ws}),
                        n_valence_humaine=int(sub.valence_human.notna().sum()), exemples=items)
    return out


def main():
    p, accords = parfumo()
    pf, fusion_stats = X.merge_perfumes(p, accords)
    m, words, vals = molecules()
    m["type"] = "molecule"
    df = pd.concat([pf, m, X.materials(), X.named_odors()], ignore_index=True)
    df["cid"] = df.cid.astype("Int64")
    for c in ("smiles", "valence_human_source", "intensity_human_source", "text", "brand", "famille_doevent",
              "sousfamille_doevent", "fragrances_doevent", "occasion", "famille_matiere_scento",
              "origine_matiere_scento", "name"):
        df[c] = df[c].fillna("")
    for c in ("valence_human_by_source", "descriptors_by_source", "text_by_source", "emotion_words_by_source",
              "humeurs_regles", "n_records_by_source"):
        df[c] = df[c].fillna("{}")
    for c in ("accords22", "accords_vec", "top_notes", "middle_notes", "base_notes", "famille_scento",
              "saisons_scento", "moments_scento", "emotion_words_annot", "emotion_words_hors_entree", "descriptors",
              "sources"):
        df[c] = df[c].map(lambda x: list(x) if isinstance(x, (list, tuple, np.ndarray)) else [])
    df = finalize(df)
    cols = ["id", "source", "type", "name", "brand", "cid", "smiles", "descriptors", "descriptors_by_source",
            "sources", "n_sources", "accords22", "famille_doevent", "sousfamille_doevent", "fragrances_doevent",
            "famille_scento", "famille_matiere_scento", "origine_matiere_scento", "occasion", "saisons_scento",
            "moments_scento", "text", "text_by_source", "valence", "arousal", "va_source", "valence_human",
            "valence_human_source", "valence_human_by_source", "intensity_human", "intensity_human_source", "fiche",
            "fiche_entree", "fiche_vide", "emotion_words", "emotion_words_by_source", "emotion_words_hors_entree",
            "humeurs_regles", "accords_vec", "top_notes", "middle_notes", "base_notes", "rating", "rating_count",
            "n_records_by_source"]
    df = df[cols]
    assert df.id.is_unique
    DERIVED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DERIVED / "odeurs.parquet", index=False)
    (DERIVED / "parfumo_accords.json").write_text(json.dumps(accords, ensure_ascii=False, indent=1))
    ex = exemples(df, words, vals)
    ex.update(exemples_extra(df))
    (DERIVED / "exemples_odeurs.json").write_text(json.dumps(ex, ensure_ascii=False, indent=1, default=str))
    (DERIVED / "fusion_parfums.json").write_text(json.dumps(fusion_stats, ensure_ascii=False, indent=1))
    pf = df[df.source == "parfumo"]
    print(f"[parfumo] fiche non vide {int((~pf.fiche_vide).sum())}, vide {int(pf.fiche_vide.sum())}")
    print(df.groupby(["type", "source"]).va_source.value_counts().to_dict())
    for s, gg in df[~df.fiche_vide].groupby("source"):
        for f in gg.sample(min(2, len(gg)), random_state=0).fiche_entree:
            print(f"  [{s}] {f}")


if __name__ == "__main__":
    main()
