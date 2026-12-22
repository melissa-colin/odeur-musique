"""Construit le dataset unifié /data1/mcolin006/odeur-musique/unifie/ (relançable, incrémental).

Usage :
  python build.py                          # tout (l'audio déjà traité n'est pas refait)
  python build.py --sources mtg_jamendo    # (re)traite seulement l'audio de ces sources, puis
                                           # regroupe et réécrit index / fichiers texte (rapide)
  python build.py --sans-verif             # sans vérification finale
Sources (noms de code/prep ou préfixes) : song_describer, musiccaps, wikimute, magnatagatune,
mtg_jamendo, jamendomaxcaps, cal500, merge, mirex_like, 4q, emotify, emid, soundtracks, deam, pmemo,
merp, eval (tous les jeux d'éval) ou un jeu d'éval (sonic_seasoning, crosscultural_taste…).

Règle « unifie/ fait foi » : un audio dont l'origine brute a été supprimée reste dans le dataset si son
fichier est dans unifie/ (sha1 du manifeste gardé) ; les audios en trop vont dans unifie/.corbeille/.

Étapes : membres (data/derived) -> audio (liens / opus / extraction, manifeste sha1) -> groupes de
doublons (recoupements connus + sha1 identique) -> écriture des dossiers et des index -> README.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from audio import dst_de, materialise, origine_dispo
from commun import (CACHE, N_JOBS, OUT, dans_unifie, met_a_la_corbeille, restaure, PREFIXE_EVAL, PREFIXE_MUSIQUE, PRIORITE_EVAL, PRIORITE_MUSIQUE,
                    compose_fiche, decoupe_fiche, droits, ecrit_si_change, jdump, masque_cibles, split_de)
from membres import membres_eval, membres_jmc, membres_musique, membres_odeurs

DOSSIERS = ["audio", "texte", "legendes", "molecule", "valence_arousal", "familles"]
EXT_FICHIER = {"texte": ".txt", "legendes": ".jsonl", "molecule": ".smi", "valence_arousal": ".json",
               "familles": ".json"}


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def rang(m) -> tuple:
    prio = PRIORITE_EVAL if m["cote"] == "eval" else PRIORITE_MUSIQUE
    return (prio.index(m["src"]) if m["src"] in prio else 99, m["mid"])


def groupes_connus(membres) -> UF:
    """Recoupements documentés : même clé (jamendo:<id>, allmusic:<id>, deam:<id>, tasty:…, guedes:…)."""
    uf = UF()
    par_cle = defaultdict(list)
    for m in membres:
        uf.find(m["mid"])
        for c in m["cles"]:
            par_cle[(m["cote"], c)].append(m["mid"])
    for mids in par_cle.values():
        for x in mids[1:]:
            uf.union(mids[0], x)
    return uf


def domines(membres, uf) -> set[str]:
    """Membres dont l'audio est inutile : un membre plus prioritaire du même groupe connu a un audio."""
    g = defaultdict(list)
    for m in membres:
        g[uf.find(m["mid"])].append(m)
    out = set()
    for ms in g.values():
        avec = sorted([m for m in ms if m["audio"]], key=rang)
        out.update(m["mid"] for m in avec[1:])
    return out


def _duree_fichier(p):
    import mutagen
    try:
        f = mutagen.File(p)
        return p, float(f.info.length) if f is not None and f.info and f.info.length else None
    except Exception:
        return p, None


# ---------------------------------------------------------------------------
def main(args):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    sources = None
    if args.sources:
        sources = set()
        for s in args.sources:
            if s == "eval":
                sources |= set(PREFIXE_EVAL.values())
            else:
                sources.add(PREFIXE_MUSIQUE.get(s) or PREFIXE_EVAL.get(s) or s.upper())

    # 1. membres ------------------------------------------------------------
    mus = membres_musique() + membres_jmc()
    ev = membres_eval()
    od = membres_odeurs()
    print(f"[membres] musique {len(mus)}, éval {len(ev)}, odeurs {len(od)} ({time.time() - t0:.0f} s)", flush=True)
    for lst in (mus, ev, od):
        ids = [m["mid"] for m in lst]
        assert len(ids) == len(set(ids)), "IDs de membres non uniques"
    sonores = mus + ev
    uf = groupes_connus(sonores)
    dom = domines(sonores, uf)
    a_traiter = [m for m in sonores if m["audio"] and m["mid"] not in dom]
    print(f"[membres] {len(dom)} audios ignorés (doublons connus d'un membre prioritaire)", flush=True)

    # 2. audio -----------------------------------------------------------------
    manifs = materialise(a_traiter, sources, n_jobs=args.jobs)
    info = {}  # mid -> (sha1, dst)
    for src, man in manifs.items():
        for r in man.itertuples(index=False):
            info[r.mid] = (r.sha1, r.dst)
    n_perdus = defaultdict(int)
    for m in sonores:
        if m["mid"] in dom or m["mid"] not in info or info[m["mid"]][0] is None:
            m["sha1"], m["a_audio"] = None, False
        else:
            m["sha1"] = info[m["mid"]][0]
            # unifie/ fait foi : l'audio est disponible si l'origine existe encore OU si le fichier est
            # dans unifie/ (ou sa corbeille). Sinon (ni l'un ni l'autre) : sans audio, sha1 gardé pour les groupes.
            m["a_audio"] = origine_dispo(m["audio"]) or dans_unifie(m["cote"], dst_de(m).name)
            if not m["a_audio"]:
                n_perdus[m["src"]] += 1
    if n_perdus:
        print(f"[audio] membres sans origine ni fichier dans unifie/ (sans audio) : {dict(n_perdus)}", flush=True)

    # 3. groupes : recoupements connus + sha1 identique (éval et train séparés) -----------
    par_h = defaultdict(list)
    for m in sonores:
        if m["sha1"]:
            par_h[(m["cote"], m["sha1"])].append(m["mid"])
    n_sha_liens = 0
    for mids in par_h.values():
        for x in mids[1:]:
            if uf.find(mids[0]) != uf.find(x):
                n_sha_liens += 1
            uf.union(mids[0], x)
    groupes = defaultdict(list)
    for m in sonores:
        groupes[uf.find(m["mid"])].append(m)
    sha_eval = {m["sha1"]: m["mid"] for m in ev if m["sha1"]}

    elements, sans_audio, retires = [], defaultdict(int), []
    for ms in groupes.values():
        ms.sort(key=rang)
        avec = [m for m in ms if m["a_audio"]]
        cote = ms[0]["cote"]
        if not avec and cote == "musique":
            for m in ms:
                sans_audio[m["src"]] += 1
            continue
        can = avec[0] if avec else ms[0]
        if cote == "musique":
            conflit = [sha_eval[m["sha1"]] for m in ms if m["sha1"] in sha_eval]
            if conflit:
                retires.append({"train": [m["mid"] for m in ms], "eval": sorted(set(conflit))})
                continue
        elements.append((can, ms))

    # types de fusion (pour le README)
    fusions = defaultdict(int)
    for can, ms in elements:
        if len(ms) < 2:
            continue
        fusions[(ms[0]["cote"], "+".join(sorted({m["src"] for m in ms})))] += len(ms) - 1

    # canoniques dont le fichier a été retiré lors d'un lancement précédent -> à refaire
    # (d'abord depuis la corbeille, sinon depuis l'origine)
    refaire = {c["mid"] for c, _ in elements if c["a_audio"] and not restaure(dst_de(c))}
    if refaire:
        print(f"[audio] {len(refaire)} fichiers canoniques à refaire", flush=True)
        materialise([c for c, _ in elements if c["mid"] in refaire], set(), forcer=refaire, n_jobs=args.jobs)
        manquent = [c for c, _ in elements if c["mid"] in refaire and not dst_de(c).exists()]
        if manquent:
            print(f"[audio] ATTENTION {len(manquent)} fichiers canoniques impossibles à refaire (indexés sans "
                  f"audio), ex. {[c['mid'] for c in manquent[:5]]}", flush=True)
            for c in manquent:
                c["a_audio"] = False

    # durées manquantes des audios retenus (métadonnées du fichier)
    manque = [str(dst_de(c)) for c, _ in elements if c["a_audio"] and not c["duree"]]
    dcache_f = CACHE / "durees.json"
    dcache = json.loads(dcache_f.read_text()) if dcache_f.exists() else {}
    todo = [p for p in manque if dcache.get(p) is None]  # None = illisible ou absent : on réessaie
    if todo:
        with ProcessPoolExecutor(args.jobs) as ex:
            for p, d in ex.map(_duree_fichier, todo, chunksize=64):
                dcache[p] = d
        dcache_f.write_text(json.dumps(dcache))
    for c, _ in elements:
        if c["a_audio"] and not c["duree"]:
            c["duree"] = dcache.get(str(dst_de(c)))

    # 4. écriture ---------------------------------------------------------------
    from common import lexicon_va  # code/prep

    attendus = defaultdict(set)  # dossier relatif -> noms de fichiers
    lignes, lignes_eval = [], []
    n_ecrits = 0
    for d in DOSSIERS + ["eval/audio", "eval/cibles"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)

    def ecrit(dossier, nom, contenu):
        nonlocal n_ecrits
        attendus[dossier].add(nom)
        n_ecrits += ecrit_si_change(OUT / dossier / nom, contenu)

    n_masques = []
    for can, ms in elements + [(m, [m]) for m in od]:
        eid = can["mid"]
        cote = can["cote"]
        codes = []
        for m in ms:
            for c in m["codes"]:
                if c not in codes:
                    codes.append(c)
        alias = [m["mid"] for m in ms if m["mid"] != eid]
        ext = can["ext"] if can.get("a_audio") else ""
        if ext:
            attendus["eval/audio" if cote == "eval" else "audio"].add(eid + ext)
        if cote == "eval":
            cib = {m["mid"]: m["cibles"] for m in ms}
            ecrit("eval/cibles", eid + ".json", jdump(cib) + "\n")
            lignes_eval.append(dict(
                id=eid, sources="|".join(codes), alias="|".join(alias), audio=bool(ext), ext_audio=ext,
                cibles=True, duree_s=round(can["duree"], 3) if can["duree"] else None,
                droits=droits(codes),
                sous_ensembles="|".join(sorted({f"{m['cibles'].get('dataset')}/{m['cibles'].get('subset')}" for m in ms}))))
            continue
        # texte
        if len(ms) == 1:
            texte = can["texte"]
        else:
            sens, emo = [], []
            for m in ms:
                s, e = decoupe_fiche(m["texte"])
                if s:
                    sens.append(s)
                emo += e
            texte = compose_fiche(sens, emo)
        texte, k = masque_cibles(texte, can.get("familles"))
        if k:
            n_masques.append(eid)
        if texte:
            ecrit("texte", eid + ".txt", texte + "\n")
        # valence / arousal : humaine du membre le plus prioritaire, sinon lexique
        va = next((m["va"] for m in ms if m["va"] and m["va"]["origine"] == "humaine"), None)
        if va is None:
            va = can["va"] or next((m["va"] for m in ms if m["va"]), None)
            if va is not None and len(ms) > 1 and texte:
                plain = texte.replace("sensory: ", " ").replace("emotion: ", " ")
                v, a, n = lexicon_va(plain)
                if n:
                    va = {**va, "valence": round(v, 4), "arousal": round(a, 4)}
        if va:
            ecrit("valence_arousal", eid + ".json", jdump(va) + "\n")
        leg = next((m["legendes"] for m in ms if m["legendes"]), None) if ext else None
        if leg:
            ecrit("legendes", eid + ".jsonl", "".join(jdump(x) + "\n" for x in leg))
        if can.get("smiles"):
            ecrit("molecule", eid + ".smi", can["smiles"] + "\n")
        if can.get("familles"):
            ecrit("familles", eid + ".json", jdump(can["familles"]) + "\n")
        if va is None:
            ova = ""
        elif va["origine"] == "humaine" and va.get("origine_arousal") in ("lexique", "absente"):
            ova = "valence_humaine"
        else:
            ova = va["origine"]
        lignes.append(dict(
            id=eid, cote=cote, sources="|".join(codes), alias="|".join(alias),
            audio=bool(ext), ext_audio=ext, texte=bool(texte), legendes=bool(leg),
            molecule=bool(can.get("smiles")), valence_arousal=bool(va), familles=bool(can.get("familles")),
            duree_s=round(can["duree"], 3) if ext and can["duree"] else None, origine_va=ova,
            droits=droits(codes), split=split_de(eid)))

    # retire les fichiers en trop (membres non canoniques, éléments disparus) — dans unifie/ seulement.
    # Les AUDIOS ne sont jamais supprimés : ils vont dans unifie/.corbeille/<date>/<dossier>/ (l'origine
    # brute a pu être supprimée : ce serait alors la seule copie). Les petits fichiers texte/json sont
    # réécrits à chaque construction et peuvent être supprimés.
    n_suppr, n_corb = 0, 0
    date = time.strftime("%Y-%m-%d_%H%M%S")
    for d in DOSSIERS + ["eval/audio", "eval/cibles"]:
        for f in os.scandir(OUT / d):
            if f.is_file() and f.name not in attendus[d]:
                if d in ("audio", "eval/audio"):
                    met_a_la_corbeille(f.path, d, date)
                    n_corb += 1
                else:
                    os.unlink(f.path)
                    n_suppr += 1
    print(f"[écriture] {n_ecrits} fichiers écrits/modifiés, {n_suppr} fichiers texte en trop supprimés, "
          f"{n_corb} audios en trop mis dans unifie/.corbeille/{date}/", flush=True)

    idx = pd.DataFrame(lignes).sort_values(["cote", "id"])
    idx.to_csv(OUT / "index.csv", index=False)
    ide = pd.DataFrame(lignes_eval).sort_values("id")
    ide.to_csv(OUT / "eval/index.csv", index=False)

    # statistiques pour le README
    stats = {
        "sans_audio": dict(sans_audio),
        "audio_ignore_domines": len(dom),
        "liens_sha1": n_sha_liens,
        "fusions": [{"cote": k[0], "sources": k[1], "membres_absorbes": v} for k, v in sorted(fusions.items())],
        "retires_train_car_eval": retires,
        "textes_masques": n_masques,
        "membres": {"musique": len(mus), "eval": len(ev), "odeurs": len(od)},
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    (CACHE / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    # statut de chaque audio d'origine (pour NETTOYAGE.md)
    canon = {c["mid"] for c, _ in elements}
    retire_ids = {x for r in retires for x in r["train"]}
    st = []
    for m in sonores:
        if not m["audio"]:
            continue
        statut = ("canonique" if m["mid"] in canon else "retire_car_eval" if m["mid"] in retire_ids
                  else "doublon" if m["mid"] in dom or m["a_audio"] else "illisible")
        st.append((m["mid"], m["src"], m["audio"], m["mode"], statut))
    pd.DataFrame(st, columns=["mid", "src", "origine", "mode", "statut"]).to_parquet(
        CACHE / "statut_audio.parquet", index=False)
    print(f"[fin] {len(idx)} éléments ({(idx.cote == 'musique').sum()} musique, {(idx.cote == 'odeur').sum()} odeur), "
          f"{len(ide)} éval ; {time.time() - t0:.0f} s", flush=True)

    if not args.sans_verif:
        import verifie
        verifie.main()
    import readme
    readme.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    ap.add_argument("--sans-verif", action="store_true")
    main(ap.parse_args())
