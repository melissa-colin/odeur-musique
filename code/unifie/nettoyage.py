"""Rapport de nettoyage (NE SUPPRIME RIEN) : unifie/NETTOYAGE.md + unifie/NETTOYAGE_chemins.tsv.

Parcourt data/ (sauf derived/, vocab/, logs/) et classe chaque fichier :
  GARDER   - lien physique d'un fichier de unifie/ (même inode) : le supprimer ne libère rien ;
           - métadonnées, README, licences, annotations (tout ce qui n'est pas classé ci-dessous).
  SUPPRIMABLE (une fois le dataset validé) :
    archive        .tar/.zip/.rar/.7z/.tar.gz (contenu déjà décompressé à côté)
    parquet_extrait parquet audio dont les mp3 sont dans unifie/ (JamendoMaxCaps, EMID)
    wav_converti   .wav convertis en .opus dans unifie/
    audio_doublon  audio d'un membre fusionné comme alias (doublon connu ou sha1 identique)
    audio_retire   audio d'entraînement retiré car présent dans l'éval
    audio_inutilise fichier audio non référencé (illisible, partiel .part/.mp4/.m4a, sources non retenues)
    features       descripteurs audio pré-calculés (non utilisés)
    cache_hf       caches de téléchargement Hugging Face (.cache/*.lock, *.metadata)
"""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

from commun import CACHE, DATA, OUT

AUDIO = {".mp3", ".wav", ".ogg", ".oga", ".flac", ".ogv", ".m4a", ".mp4", ".part", ".opus", ".webm", ".aac"}
ARCH = (".tar", ".zip", ".rar", ".7z", ".tar.gz", ".tgz")
RACINES = ["musique", "gout", "odeur_musique", "odeurs"]
NOTE = {
    "archive": "archives déjà décompressées à côté (vérifier) ; les .tar MTG-Jamendo sont supprimés par download.py --remove après décompression",
    "parquet_extrait": "mp3 extraits dans unifie/audio (seule copie une fois le parquet supprimé : unifie/ fait foi) ; music.parquet / code/prep y pointent encore (audio_path = parquet::ligne) ; EMID : les images des parquet seraient perdues (non utilisées)",
    "wav_converti": "convertis en .opus 96 kb/s dans unifie/ (seule copie une fois le .wav supprimé : unifie/ fait foi ; re-téléchargeables, MusicCaps seulement depuis YouTube et pas toujours)",
    "audio_doublon": "doublons fusionnés : un autre fichier sert d'audio à l'élément",
    "audio_retire": "train retiré car identique à un audio d'éval (l'audio d'éval est gardé)",
    "audio_inutilise": "non référencé par unifie/ (fichier vide, partiel, ou source non retenue : MOODO…)",
    "features": "descripteurs pré-calculés des jeux d'origine, non utilisés",
    "cache_hf": "verrous / métadonnées de téléchargement Hugging Face",
}


def go(x):
    return f"{x / 1e9:,.2f} Go".replace(",", " ")


def main():
    inodes = set()
    for d in ("audio", "eval/audio"):
        for f in os.scandir(OUT / d):
            st = f.stat()
            if st.st_nlink > 1:
                inodes.add((st.st_dev, st.st_ino))
    sa = pd.read_parquet(CACHE / "statut_audio.parquet")
    statut_fichier = {}
    parquets_extraits = set()
    for o, mode, s in zip(sa.origine, sa["mode"], sa.statut):
        if mode == "parquet":
            if s == "canonique":
                parquets_extraits.add(o.rsplit("::", 1)[0])
            continue
        prev = statut_fichier.get(o)
        if prev != "canonique":  # un même fichier peut servir à deux membres
            statut_fichier[o] = s if mode != "opus" or s != "canonique" else "converti"
    import subprocess
    mtg_en_cours = subprocess.run(["pgrep", "-f", "mtg_loop.sh|download.py --dataset autotagging_moodtheme"],
                                  capture_output=True).returncode == 0
    mc_en_cours = subprocess.run(["pgrep", "-f", "dl.sh musiccaps"], capture_output=True).returncode == 0
    rows = []
    for rac in RACINES:
        for root, _, files in os.walk(DATA / rac):
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                low = fn.lower()
                ext = Path(low).suffix
                if (st.st_dev, st.st_ino) in inodes:
                    cat = "GARDER_lien"
                elif mtg_en_cours and "/mtg_jamendo/audio/" in p and ".tar" in low:
                    cat = "GARDER_mtg_en_cours"  # archives pas encore décompressées
                elif mc_en_cours and "/musiccaps/audio/" in p:
                    cat = "GARDER_musiccaps_en_cours"  # téléchargement YouTube en cours
                elif low.endswith(ARCH):
                    cat = "archive"
                elif p in parquets_extraits:
                    cat = "parquet_extrait"
                elif "/.cache/" in p and (low.endswith(".lock") or low.endswith(".metadata")):
                    cat = "cache_hf"
                elif "/features/" in p or "/features" == root[-9:]:
                    cat = "features"
                elif ext in AUDIO or ".mp3" in low or "/mtg_jamendo/audio/" in p:
                    s = statut_fichier.get(p)
                    cat = {"converti": "wav_converti", "doublon": "audio_doublon",
                           "retire_car_eval": "audio_retire"}.get(s, "audio_inutilise")
                    if "/mtg_jamendo/audio/" in p and s is None:
                        cat = "GARDER_mtg_en_cours"  # téléchargement / décompression en cours
                else:
                    cat = "GARDER"
                rows.append((cat, p, st.st_size))
    df = pd.DataFrame(rows, columns=["categorie", "chemin", "octets"])
    df.sort_values(["categorie", "chemin"]).to_csv(OUT / "NETTOYAGE_chemins.tsv", sep="\t", index=False)

    def par_dossier(g, prof=4):
        agg = defaultdict(lambda: [0, 0])
        for p, o in zip(g.chemin, g.octets):
            rel = os.path.relpath(p, DATA).split(os.sep)
            k = "data/" + "/".join(rel[:prof]) + ("/…" if len(rel) > prof else "")
            agg[k][0] += 1
            agg[k][1] += o
        return sorted(agg.items(), key=lambda x: -x[1][1])

    L = ["# Nettoyage des données brutes (rapport, RIEN n'a été supprimé)\n",
         "Généré par `code/unifie/nettoyage.py`. À n'appliquer qu'APRÈS validation du dataset unifié. Liste complète, "
         "fichier par fichier : `NETTOYAGE_chemins.tsv` (categorie, chemin, octets). Parcourus : "
         + ", ".join(f"data/{r}" for r in RACINES) + " (data/derived, data/vocab et data/logs ne sont pas concernés).\n",
         "## Liens physiques : pourquoi supprimer l'original ne libère rien\n",
         "La plupart des audios de `unifie/audio/` sont des LIENS PHYSIQUES vers les fichiers de `data/` : deux noms pour "
         "les mêmes octets sur le disque. Les octets ne sont libérés que quand le DERNIER nom disparaît. Supprimer "
         "l'original dans `data/` ne libère donc rien (unifie/ garde le fichier, qui reste entier et lisible) ; "
         "supprimer unifie/ ne libère rien non plus tant que l'original existe. Ces fichiers sont classés "
         "`GARDER_lien` : les garder dans `data/` ne coûte rien, et les supprimer ne fait gagner aucune place.\n",
         "## Règle « unifie/ fait foi » (à lire avant de supprimer quoi que ce soit)\n",
         "Le 12/12, la suppression des `.wav` convertis et des parquet extraits, suivie d'une reconstruction, a fait "
         "disparaître MusicCaps et MERP de l'index et l'audio de Sonic Seasoning / Cross-cultural de l'éval : "
         "`build.py` considérait un membre dont l'origine brute n'existait plus comme sans audio, puis SUPPRIMAIT le "
         ".opus devenu « en trop ». Corrigé (13/12) : un membre dont l'origine a disparu mais dont le fichier est "
         "dans `unifie/audio`, `unifie/eval/audio` ou `unifie/.corbeille/` reste avec audio (sha1 et durée du "
         "manifeste `unifie/.cache/audio/<SRC>.parquet`, sans ré-extraction) ; idem pour l'index JamendoMaxCaps et "
         "les légendes JMC (caches de `unifie/.cache`). `build.py` ne supprime plus jamais d'audio : les fichiers en "
         "trop vont dans `unifie/.corbeille/<date>/`. Pour `parquet_extrait` et `wav_converti`, le fichier de "
         "`unifie/` devient alors la SEULE copie : ne jamais vider `unifie/audio` ni la corbeille sans vérifier.\n"]
    tot = df.groupby("categorie").agg(fichiers=("chemin", "size"), octets=("octets", "sum")).reset_index()
    L.append("## Résumé\n")
    L.append("| catégorie | fichiers | taille | remarque |\n|---|---|---|---|")
    for r in tot.itertuples(index=False):
        rem = NOTE.get(r.categorie, {"GARDER": "métadonnées, annotations, README, licences : à garder",
                                     "GARDER_lien": "lien physique présent dans unifie/ (voir ci-dessus)",
                                     "GARDER_musiccaps_en_cours": "MusicCaps en cours de re-téléchargement (dl.sh musiccaps) : le veilleur ajout_musiccaps.sh relancera ce rapport",
                                     "GARDER_mtg_en_cours": "MTG-Jamendo en cours de téléchargement / décompression : le veilleur ajout_mtg.sh relancera ce rapport"}.get(r.categorie, ""))
        L.append(f"| {r.categorie} | {r.fichiers} | {go(r.octets)} | {rem} |")
    sup = df[~df.categorie.str.startswith("GARDER")]
    L.append(f"\n**Place libérable en supprimant tout ce qui est SUPPRIMABLE : {go(sup.octets.sum())}** "
             "(les fichiers `GARDER_lien` ne comptent pas : ils ne libéreraient rien).\n")
    L.append("## Supprimable, par dossier\n")
    for cat in sorted(sup.categorie.unique()):
        g = sup[sup.categorie == cat]
        L.append(f"### {cat} — {len(g)} fichiers, {go(g.octets.sum())}\n\n{NOTE.get(cat, '')}\n")
        L.append("| chemin | fichiers | taille |\n|---|---|---|")
        for k, (n, o) in par_dossier(g)[:40]:
            L.append(f"| `{k}` | {n} | {go(o)} |")
        L.append("")
    L.append("## À GARDER\n")
    L.append("- README, licences, fichiers de métadonnées et d'annotations des sources (csv, tsv, json, jsonl, xlsx…) : "
             "ils documentent l'origine et permettent de reconstruire `data/derived` et `unifie/` (dont "
             "`jamendomaxcaps/*.jsonl` et `final_caption30sec.jsonl`).\n"
             "- Tous les fichiers `GARDER_lien` (audio partagé avec unifie/).\n"
             "- `data/derived/` (music/odeurs/eval.parquet) : source de `unifie/`.\n")
    g = df[df.categorie == "GARDER"]
    L.append("Principaux dossiers gardés (métadonnées) :\n\n| chemin | fichiers | taille |\n|---|---|---|")
    for k, (n, o) in par_dossier(g, 2)[:30]:
        L.append(f"| `{k}` | {n} | {go(o)} |")
    (OUT / "NETTOYAGE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(tot.assign(go=tot.octets / 1e9).to_string())
    print("[nettoyage] supprimable", go(sup.octets.sum()))


if __name__ == "__main__":
    main()
