"""Vérification de unifie/ : comptes, cohérence index <-> fichiers, durées lisibles, fuites de cibles.

Écrit unifie/.cache/verif.json (repris dans le README) et affiche un résumé.
Usage : python verifie.py [--echantillon 2000]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from commun import CACHE, N_JOBS, OUT

MODALITES = {"texte": ".txt", "legendes": ".jsonl", "molecule": ".smi", "valence_arousal": ".json",
             "familles": ".json"}
RE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
RE_VA = re.compile(r"\b(valence|arousal)\b", re.I)


def _duree(p):
    import mutagen
    try:
        f = mutagen.File(p)
        if f is not None and f.info is not None and f.info.length:
            return p, float(f.info.length), None
        return p, None, "pas de durée dans les métadonnées"
    except Exception as e:
        return p, None, repr(e)[:200]


def _lit(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def main(echantillon: int = 2000):
    res = {"problemes": []}
    pb = res["problemes"]
    idx = pd.read_csv(OUT / "index.csv", keep_default_na=False, dtype=str)
    ide = pd.read_csv(OUT / "eval/index.csv", keep_default_na=False, dtype=str)
    vrai = lambda s: s.str.lower() == "true"  # noqa: E731

    # 1. comptes par dossier
    comptes, place = {}, {"octets_propres": 0, "octets_partages": 0, "n_liens": 0}
    for d in ["audio", "texte", "legendes", "molecule", "valence_arousal", "familles", "eval/audio", "eval/cibles"]:
        n = 0
        for f in os.scandir(OUT / d):
            if f.is_file():
                n += 1
                if d.endswith("audio"):
                    st = f.stat()
                    if st.st_nlink > 1:
                        place["octets_partages"] += st.st_size
                        place["n_liens"] += 1
                    else:
                        place["octets_propres"] += st.st_size
        comptes[d] = n
    tot_autres = 0
    for root, _, files in os.walk(OUT):
        if "/audio" in root or "/.cache" in root:
            continue
        for fn in files:
            tot_autres += os.stat(os.path.join(root, fn)).st_blocks * 512
    place["octets_metadonnees_sur_disque"] = tot_autres
    res["comptes"], res["place"] = comptes, place

    # 2. IDs
    tous = list(idx.id) + list(ide.id)
    mauvais = [i for i in tous if not RE_ID.match(i)]
    if mauvais:
        pb.append(f"{len(mauvais)} IDs hors [A-Za-z0-9_-], ex. {mauvais[:3]}")
    if len(set(tous)) != len(tous):
        pb.append("IDs en double dans les index")
    alias = {a for s in list(idx.alias) + list(ide.alias) for a in s.split("|") if a}
    if alias & set(tous):
        pb.append(f"{len(alias & set(tous))} alias utilisés aussi comme ID")

    # 3. index <-> fichiers
    coh = {}

    def compare(nom, attendus: set, dossier):
        presents = {f.name for f in os.scandir(OUT / dossier) if f.is_file()}
        manq, trop = attendus - presents, presents - attendus
        coh[nom] = {"attendus": len(attendus), "presents": len(presents), "manquants": len(manq), "en_trop": len(trop)}
        if manq or trop:
            pb.append(f"{nom}: {len(manq)} manquants (ex. {sorted(manq)[:3]}), {len(trop)} en trop (ex. {sorted(trop)[:3]})")

    a = idx[vrai(idx.audio)]
    compare("audio", set(a.id + a.ext_audio), "audio")
    for mod, ext in MODALITES.items():
        compare(mod, set(idx[vrai(idx[mod])].id + ext), mod)
    a = ide[vrai(ide.audio)]
    compare("eval/audio", set(a.id + a.ext_audio), "eval/audio")
    compare("eval/cibles", set(ide.id + ".json"), "eval/cibles")
    res["coherence"] = coh

    # 4. durées (métadonnées) : échantillon + toutes celles sans durée connue
    random.seed(0)
    pistes = [(f"audio/{i}{e}", d) for i, e, d in zip(idx.id, idx.ext_audio, idx.duree_s) if e]
    pistes += [(f"eval/audio/{i}{e}", d) for i, e, d in zip(ide.id, ide.ext_audio, ide.duree_s) if e]
    sans = [p for p, d in pistes if not d]
    ech = random.sample([p for p, d in pistes if d], min(echantillon, len(pistes)))
    connue = dict(pistes)
    lus, illisibles, ecarts = 0, [], []
    with ProcessPoolExecutor(N_JOBS) as ex:
        for p, d, err in ex.map(_duree, [str(OUT / x) for x in sans + ech], chunksize=32):
            rel = os.path.relpath(p, OUT)
            if d is None:
                illisibles.append((rel, err))
                continue
            lus += 1
            if connue.get(rel) and abs(float(connue[rel]) - d) > max(2.0, 0.05 * d):
                ecarts.append((rel, float(connue[rel]), round(d, 2)))
    res["durees"] = {"verifiees": len(sans) + len(ech), "sans_duree_dans_index": len(sans), "lisibles": lus,
                     "illisibles": illisibles[:50], "n_illisibles": len(illisibles),
                     "ecarts_index_vs_fichier": ecarts[:20], "n_ecarts": len(ecarts)}
    if illisibles:
        pb.append(f"{len(illisibles)} audios sans durée lisible (ex. {illisibles[:2]})")

    # 5. fuites dans les textes d'entrée
    ids_txt = list(idx[vrai(idx.texte)].id)
    with ProcessPoolExecutor(N_JOBS) as ex:
        textes = dict(zip(ids_txt, ex.map(_lit, [str(OUT / "texte" / f"{i}.txt") for i in ids_txt], chunksize=512)))
    va = [i for i, t in textes.items() if RE_VA.search(t)]
    strict, doux, mots_doux = [], 0, Counter()
    for i in idx[vrai(idx.familles) & vrai(idx.texte)].id:
        fam = json.loads(open(OUT / "familles" / f"{i}.json", encoding="utf-8").read())
        t = textes[i].lower()
        labels_stricts, labels_mots = [], []
        d = fam.get("doevent", {})
        for k in ("libelle_roue", "sous_famille", "famille"):
            if d.get(k):
                (labels_stricts if " " in d[k].strip() else labels_mots).append(d[k])
        for k, v in fam.get("scento", {}).items():
            (labels_stricts if " " in v.strip() else labels_mots).append(v)
        acc = fam.get("parfumo", [])
        if len(acc) >= 2:
            labels_stricts.append(", ".join(acc))
        labels_mots += acc
        if any(re.search(r"(?<![a-z])" + re.escape(l.lower()) + r"(?![a-z])", t) for l in labels_stricts):
            strict.append(i)
        hits = [l.lower() for l in labels_mots if re.search(r"\b" + re.escape(l.lower()) + r"\b", t)]
        if hits:
            doux += 1
            mots_doux.update(hits)
    marqueurs = [i for i, t in textes.items() if re.search(r"\b(famil(y|le|ies)|accords?)\s*:", t, re.I)]
    res["fuites"] = {"textes": len(textes), "valence_arousal": len(va), "ex_va": va[:5],
                     "libelle_famille_exact": len(strict), "ex_libelle": strict[:5],
                     "marqueur_famille": len(marqueurs),
                     "fuite_douce_mot_de_famille": doux, "mots_doux_frequents": mots_doux.most_common(10)}
    if va:
        pb.append(f"{len(va)} textes contiennent valence/arousal (ex. {va[:3]})")
    if strict:
        pb.append(f"{len(strict)} textes contiennent un libellé de famille exact (ex. {strict[:3]})")

    # 6. répartition
    res["split"] = idx.groupby(["cote", "split"]).size().unstack(fill_value=0).to_dict(orient="index")
    (CACHE / "verif.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("[verif] comptes", comptes)
    print("[verif] place", {k: (f"{v / 1e9:.1f} Go" if k.startswith("octets") else v) for k, v in place.items()})
    print("[verif] durées", {k: v for k, v in res["durees"].items() if not isinstance(v, list)})
    print("[verif] fuites", {k: v for k, v in res["fuites"].items() if not k.startswith("ex_")})
    print("[verif] PROBLÈMES" if pb else "[verif] aucun problème", *pb, sep="\n  ")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--echantillon", type=int, default=2000)
    main(ap.parse_args().echantillon)
