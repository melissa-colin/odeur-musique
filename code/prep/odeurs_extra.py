"""Sources odeur ajoutées en v3 (appelé par build_odeurs.py).

Parfums : Parfumo (déjà construit) + perfume-dataset (junyeong-nero, = copie de Parfumo, rattaché par URL),
doevent_perfume, scento, kaggle_luckyscent, perfume_occasion (textes originaux). Une ligne par parfum : les
enregistrements de plusieurs sources qui ont le même (marque, nom) normalisés sont fusionnés.
Autres lignes : matières premières Scento (type=matiere), odeurs nommées Moss 2016 et Dejou 2026
(type=odeur_nommee, valence humaine).
Cibles (jamais dans fiche_entree) : accords22 (Parfumo), famille_doevent / sousfamille_doevent /
fragrances_doevent, famille_scento, famille_matiere_scento, valence/arousal.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import defaultdict

import pandas as pd

from common import DATA, dedup

O = DATA / "odeurs"

# ---------------------------------------------------------------------------
# Normalisation nom / marque
# ---------------------------------------------------------------------------
_CONC = ["extrait de parfum", "parfum extrait", "eau de parfum", "eau de toilette", "eau de cologne",
         "perfume oil", "oil perfume", "parfum", "perfume", "extrait", "cologne", "edp", "edt", "edc", "oil"]
_CONC_RE = re.compile(r"(?:\s+(?:" + "|".join(_CONC) + r"))+$")
_BRAND_DROP = {"parfums", "parfum", "perfumes", "perfume", "perfumery", "fragrances", "paris", "london", "profumi"}
_BRAND_ALIAS = {  # alias vérifiés à la main contre les marques Parfumo (variantes d'écriture d'une même maison)
    "ysl": "yves saint laurent", "christian dior": "dior", "parfums christian dior": "dior",
    "maison martin margiela": "maison margiela", "comme des garcons parfums": "comme des garcons",
    "rabanne": "paco rabanne", "frederic malle": "editions de frederic malle", "initio prives": "initio",
    "pantheon roma": "pantheon", "annick goutal": "goutal", "james heeley": "heeley",
    "stephane humbert lucas 777": "stephane humbert lucas", "widian": "widian aj arabia",
    "nicolai": "nicolai de nicolai", "de nicolai": "nicolai de nicolai", "carner barcelona": "carner",
    "profumum": "profumum roma", "by kilian": "kilian", "mona di orio": "maison mona di orio",
    "a lab on fire": "what we do is secret a lab on fire", "masque milano": "masque",
    "farmacia ss annunziata dal 1561": "farmacia ss annunziata", "ensar oud": "ensar oud oriscent",
    "xerjoff casamorati": "xerjoff", "bulgari": "bvlgari", "bond no 9 i love ny": "bond no 9",
    "demeter fragrance library": "demeter fragrance library the library of fragrance",
    "the library of fragrance": "demeter fragrance library the library of fragrance",
    "ungaro": "emanuel ungaro", "atkinsons 1799": "atkinsons", "100 bon": "100bon",
    "pierre guillaume parfumerie generale": "pierre guillaume", "tom ford private blend": "tom ford",
    "comme des garcons olfactory library": "comme des garcons",
}


def norm(s) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    s = s.replace("&", " and ").replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def norm_brand(b) -> str:
    b = norm(b)
    b = _BRAND_ALIAS.get(b, b)
    t = [w for w in b.split() if w not in _BRAND_DROP]
    b = " ".join(t) if t else b
    return _BRAND_ALIAS.get(b, b)


def norm_name(n) -> str:
    n = norm(n)
    m = _CONC_RE.sub("", n).strip()
    return m or n


def name_variants(name: str, brand: str) -> list[str]:
    """Nom normalisé, puis sans la marque en tête, puis sans année finale."""
    n = norm_name(name)
    out = [n]
    if brand and n.startswith(brand + " ") and len(n) > len(brand) + 1:
        out.append(n[len(brand) + 1:])
    for x in list(out):
        y = re.sub(r"\s+(19|20)\d\d$", "", x)
        if y != x and y:
            out.append(y)
    return list(dict.fromkeys(out))


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", norm(s)).strip("_") or "x"


def split_semi(x) -> list[str]:
    return [t.strip() for t in x.split(";") if t.strip()] if isinstance(x, str) else []


def split_comma(x) -> list[str]:
    return [t.strip() for t in x.split(",") if t.strip()] if isinstance(x, str) else []


# ---------------------------------------------------------------------------
# Lecture des sources parfum
# ---------------------------------------------------------------------------
def rec(source, rid, name, brand, notes, text="", **kw):
    return dict(source=source, rid=rid, name=str(name).strip(), brand=str(brand or "").strip(),
                notes=[n for n in notes if n], text=text.strip() if isinstance(text, str) else "", **kw)


def read_scento():
    s = pd.read_csv(O / "scento/perfumes.csv")
    out = []
    for r in s.itertuples(index=False):
        fam = [f for f in (r.family, r.secondary_family) if isinstance(f, str) and f.strip()]
        out.append(rec("scento", r.id, r.name, r.house, split_semi(r.notes), r.description,
                       top=split_semi(r.top_notes), mid=split_semi(r.heart_notes), base=split_semi(r.base_notes),
                       emotion=split_semi(r.character), famille_scento=fam,
                       saisons=split_semi(r.seasons), moments=split_semi(r.times_of_day)))
    print(f"[scento] {len(out)} parfums")
    return out


def read_luckyscent():
    k = pd.read_csv(O / "kaggle_luckyscent/final_perfume_data.csv", encoding="latin-1")
    out = [rec("kaggle_luckyscent", i, r.Name, r.Brand, split_comma(r.Notes), r.Description)
           for i, r in enumerate(k.itertuples(index=False))]
    print(f"[kaggle_luckyscent] {len(out)} parfums ({int(k.Notes.isna().sum())} sans notes)")
    return out


def read_doevent():
    d = pd.read_json(O / "doevent_perfume/perfumes.jsonl", lines=True)
    out = []
    for i, r in enumerate(d.itertuples(index=False)):
        ing = list(r.ingredients) if isinstance(r.ingredients, (list, tuple)) else []
        out.append(rec("doevent_perfume", i, r.name_perfume, r.brand, ing, r.description,
                       famille_doevent=r.family or "", sousfamille_doevent=r.subfamily or "",
                       fragrances_doevent=r.fragrances or ""))
    print(f"[doevent_perfume] {len(out)} parfums")
    return out


OCC_LABELS = {0: "everyday", 1: "going out", 2: "formal", 3: "casual-relaxed"}


def read_occasion():
    o = pd.read_parquet(O / "perfume_occasion/data/original-00000-of-00001.parquet")
    out = [rec("perfume_occasion", r.sample_id, r.perfume_name, "", [], r.text, occasion=OCC_LABELS[int(r.label)])
           for r in o.itertuples(index=False)]
    print(f"[perfume_occasion] {len(out)} textes originaux (split 'augmented' ignoré)")
    return out


def perfume_dataset_moods() -> dict:
    """URL Parfumo -> {humeur: score}, en appliquant mood_rules.json exactement comme src/normalize/moods.py
    (accords ∪ notes ∪ termes de la description gabarit, scores additionnés, plafonnés à 0,99)."""
    base = O / "perfume_moods"
    d = pd.read_parquet(base / "data/data.parquet")
    rules = json.loads((base / "config/mood_rules.json").read_text())
    onto = {m["mood_name"] for m in json.loads((base / "config/mood_ontology.json").read_text())}
    can = lambda v: re.sub(r"\s+", " ", str(v or "").strip().lower())  # = src/utils/text.canonicalize
    out = {}
    for r in d.itertuples(index=False):
        acc = {can(v) for v in r.main_accords}
        notes = {can(v) for f in (r.top_notes, r.middle_notes, r.base_notes) for v in f}
        desc = can(r.description)
        sc = defaultdict(float)
        for rule in rules:
            hit = bool(acc & {can(v) for v in rule.get("accords", [])}) or \
                bool(notes & {can(v) for v in rule.get("notes", [])}) or \
                bool(desc and any(t in desc for t in rule.get("description_terms", [])))
            if hit:
                for m, w in rule["moods"].items():
                    sc[m] += float(w)
        sc = {m: round(min(v, 0.99), 2) for m, v in sorted(sc.items(), key=lambda x: -x[1]) if m in onto}
        out[r.source_url] = sc
    n = sum(1 for v in out.values() if v)
    print(f"[perfume_moods] {len(d)} lignes perfume-dataset ({d.source_url.nunique()} URL), "
          f"{n} avec ≥ 1 humeur par règles")
    return out


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------
SRC_ORDER = ["parfumo", "perfume_dataset", "scento", "kaggle_luckyscent", "doevent_perfume", "perfume_occasion"]
TEXT_ORDER = ["scento", "kaggle_luckyscent", "doevent_perfume", "perfume_occasion"]


def merge_perfumes(parfumo: pd.DataFrame, accords_all: list[str]):
    """parfumo : sortie de build_odeurs.parfumo() (avec colonnes pf_brand, pf_name, url)."""
    ents = {}           # id -> dict
    index = {}          # (marque, nom) -> id canonique
    by_name = defaultdict(set)  # nom -> {(marque, id)}
    stats = defaultdict(lambda: defaultdict(int))

    def new_ent(eid, name, brand):
        e = dict(id=eid, disp=f"{name} ({brand})" if brand else name, brand=brand, srcs=[], notes={},
                 texts={}, emo={}, top=[], mid=[], base=[], accords22=[], accords_vec=[], rating=math.nan,
                 rating_count=math.nan, famille_doevent="", sousfamille_doevent="", fragrances_doevent="",
                 famille_scento=[], saisons=[], moments=[], occasion="", moods={}, nrec=defaultdict(int))
        ents[eid] = e
        return e

    def register(eid, name, brand):
        b = norm_brand(brand)
        for v in name_variants(name, b):
            index.setdefault((b, v), eid)
            by_name[v].add((b, eid))

    # 1. Parfumo : une entité par URL ; à clé égale, l'entité canonique = la plus notée
    p = parfumo.sort_values("rating_count", ascending=False, na_position="last")
    url2id = {}
    for r in p.itertuples(index=False):
        e = new_ent(r.id, r.pf_name, r.pf_brand)
        e["disp"] = r.name
        e["srcs"].append("parfumo")
        e["nrec"]["parfumo"] += 1
        if len(r.descriptors):
            e["notes"]["parfumo"] = list(r.descriptors)
        e.update(top=list(r.top_notes), mid=list(r.middle_notes), base=list(r.base_notes),
                 accords22=list(r.accords22), accords_vec=list(r.accords_vec), rating=r.rating,
                 rating_count=r.rating_count)
        register(r.id, r.pf_name, r.pf_brand)
        url2id[r.url] = r.id
    # 2. perfume-dataset : même URL Parfumo -> humeurs par règles
    moods = perfume_dataset_moods()
    for url, sc in moods.items():
        eid = url2id.get(url)
        if eid is None:
            stats["perfume_dataset"]["sans_parfumo"] += 1
            continue
        e = ents[eid]
        stats["perfume_dataset"]["rattaches"] += 1
        if "perfume_dataset" not in e["srcs"]:
            e["srcs"].append("perfume_dataset")
        e["nrec"]["perfume_dataset"] += 1
        if sc:
            e["moods"] = sc
            e["emo"]["perfume_dataset"] = list(sc)
    # 3. autres sources, dans l'ordre
    recs = read_scento() + read_luckyscent() + read_doevent() + read_occasion()
    for r in recs:
        src = r["source"]
        b = norm_brand(r["brand"])
        eid = None
        if b:
            for v in name_variants(r["name"], b):
                eid = index.get((b, v))
                if eid:
                    break
        else:  # perfume_occasion : nom seul, accepté seulement si toutes les entités de ce nom ont la même marque
            cands = by_name.get(norm_name(r["name"]), set())
            brands = {bb for bb, _ in cands}
            if len(brands) == 1:
                eid = index[(brands.pop(), norm_name(r["name"]))]
            elif len(brands) > 1:
                stats[src]["nom_ambigu"] += 1
        if eid is None:
            base_id = eid = f"{src}:{slug(r['brand'] + ' ' + r['name'])}"
            n = 2
            while eid in ents:  # même slug mais clé normalisée différente : entité distincte
                eid, n = f"{base_id}_{n}", n + 1
            new_ent(eid, r["name"], r["brand"])
            stats[src]["nouveaux"] += 1
            register(eid, r["name"], r["brand"])
        else:
            e0 = ents[eid]
            if src in e0["srcs"]:
                stats[src]["doublon_interne"] += 1
            else:
                stats[src]["rattaches_existant"] += 1
                for s0 in e0["srcs"]:
                    stats[src][f"avec_{s0}"] += 1
        e = ents[eid]
        if src not in e["srcs"]:
            e["srcs"].append(src)
        e["nrec"][src] += 1
        e["notes"].setdefault(src, [])
        e["notes"][src] = dedup(e["notes"][src] + [n.lower() for n in r["notes"]])
        if not e["notes"][src]:
            del e["notes"][src]
        if r["text"]:
            e["texts"].setdefault(src, [])
            if r["text"] not in e["texts"][src]:
                e["texts"][src].append(r["text"])
        if r.get("emotion"):
            e["emo"][src] = dedup(e["emo"].get(src, []) + [w.lower() for w in r["emotion"]])
        if src == "scento":
            if not e["top"] and not e["mid"] and not e["base"]:
                e.update(top=r["top"], mid=r["mid"], base=r["base"])
            e["famille_scento"] = e["famille_scento"] or r["famille_scento"]
            e["saisons"] = e["saisons"] or r["saisons"]
            e["moments"] = e["moments"] or r["moments"]
        elif src == "doevent_perfume" and not e["famille_doevent"]:
            e.update(famille_doevent=r["famille_doevent"], sousfamille_doevent=r["sousfamille_doevent"],
                     fragrances_doevent=r["fragrances_doevent"])
        elif src == "perfume_occasion" and not e["occasion"]:
            e["occasion"] = r["occasion"]

    rows = []
    for e in ents.values():
        srcs = sorted(e["srcs"], key=SRC_ORDER.index)
        desc = dedup(w for s in SRC_ORDER for w in e["notes"].get(s, []))
        texts = [t for s in TEXT_ORDER for t in e["texts"].get(s, [])]
        rule_only = set(e["emo"].get("perfume_dataset", [])) - {w for s, ws in e["emo"].items()
                                                                  if s != "perfume_dataset" for w in ws}
        rows.append(dict(
            id=e["id"], source=srcs[0], type="parfum", name=e["disp"], brand=e["brand"],
            descriptors=desc, descriptors_by_source=json.dumps({s: e["notes"][s] for s in SRC_ORDER
                                                                if s in e["notes"]}, ensure_ascii=False),
            sources=srcs, n_sources=len(srcs), accords22=e["accords22"], accords_vec=e["accords_vec"],
            top_notes=e["top"], middle_notes=e["mid"], base_notes=e["base"], text=" ".join(texts),
            text_by_source=json.dumps(e["texts"], ensure_ascii=False),
            emotion_words_annot=dedup(w for s in ("scento", "perfume_dataset") for w in e["emo"].get(s, [])),
            emotion_words_by_source=json.dumps(e["emo"], ensure_ascii=False),
            emotion_words_hors_entree=sorted(rule_only),
            humeurs_regles=json.dumps(e["moods"]),
            famille_doevent=e["famille_doevent"], sousfamille_doevent=e["sousfamille_doevent"],
            fragrances_doevent=e["fragrances_doevent"], famille_scento=e["famille_scento"],
            saisons_scento=e["saisons"], moments_scento=e["moments"], occasion=e["occasion"],
            n_records_by_source=json.dumps(dict(e["nrec"])),
            rating=e["rating"], rating_count=e["rating_count"],
        ))
    df = pd.DataFrame(rows)
    for s in SRC_ORDER:
        print(f"[fusion] {s}: " + ", ".join(f"{k}={v}" for k, v in sorted(stats[s].items())))
    multi = df[df.n_sources > 1]
    print(f"[fusion] {len(df)} parfums ; {len(multi)} avec ≥ 2 sources ; combinaisons :")
    print(multi.sources.map(lambda s: "+".join(s)).value_counts().head(20).to_string())
    return df, {k: dict(v) for k, v in stats.items()}


# ---------------------------------------------------------------------------
# Matières premières et odeurs nommées
# ---------------------------------------------------------------------------
def materials() -> pd.DataFrame:
    m = pd.read_csv(O / "scento/materials.csv")
    rows = [dict(id=f"scento_mat:{r.id}", source="scento", type="matiere", name=r.name,
                 descriptors=[r.name.lower()], descriptors_by_source=json.dumps({"scento": [r.name.lower()]}),
                 sources=["scento"], n_sources=1, text=r.smell if isinstance(r.smell, str) else "",
                 famille_matiere_scento=r.material_family if isinstance(r.material_family, str) else "",
                 origine_matiere_scento=r.origin if isinstance(r.origin, str) else "")
            for r in m.itertuples(index=False)]
    print(f"[scento matières] {len(rows)}")
    return pd.DataFrame(rows)


def named_odors() -> pd.DataFrame:
    """Moss 2016 : Pleas. 1–7 -> (x−1)/6, Int. 1–7 -> intensity_human (x−1)/6.
    Dejou 2026 : Hedonicity 1–9 (Dravnieks et al. 1984) -> (x−1)/8."""
    rows = []
    m = pd.read_csv(O / "moss2016/moss2016_norms.csv")
    for r in m.itertuples(index=False):
        v = (r[m.columns.get_loc("Pleas.")] - 1) / 6
        it = (r[m.columns.get_loc("Int.")] - 1) / 6
        rows.append(dict(id=f"moss2016:{slug(r.Odor)}", source="moss2016", name=r.Odor, text=r.Odor,
                         valence_human=v, valence_human_source="moss2016",
                         valence_human_by_source=json.dumps({"moss2016": round(v, 4)}),
                         intensity_human=it, intensity_human_source="moss2016"))
    d = pd.read_csv(O / "dejou2026/dejou2026_fig1D_odorant_hedonicity.csv")
    for r in d.itertuples(index=False):
        v = (r.Hedonicity - 1) / 8
        rows.append(dict(id=f"dejou2026:{slug(r.Odorant)}", source="dejou2026", name=r.Odorant, text=r.Odorant,
                         valence_human=v, valence_human_source="dejou2026",
                         valence_human_by_source=json.dumps({"dejou2026": round(v, 4)}),
                         intensity_human=math.nan, intensity_human_source=""))
    df = pd.DataFrame(rows)
    df["type"] = "odeur_nommee"
    df["sources"] = df.source.map(lambda s: [s])
    df["n_sources"] = 1
    df["descriptors"] = [[] for _ in range(len(df))]
    df["descriptors_by_source"] = "{}"
    assert df.id.is_unique, df.id[df.id.duplicated()].tolist()
    print(f"[odeurs nommées] moss2016 {len(m)}, dejou2026 {len(d)} (Hedonicity {d.Hedonicity.min()}–"
          f"{d.Hedonicity.max()})")
    return df
