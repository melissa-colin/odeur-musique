"""Paires parfum <-> chanson : recherche YouTube, extrait audio, CLAP (comme l'éval).

Sur deepeirb (env odeur), dans code/pubs/ :
  python audio.py paires      -> data/pubs_parfums/paires.csv (curation.csv + correspondances.csv + pubs_brut.csv)
  python audio.py chercher    -> data/pubs_parfums/recherche.csv (5 résultats ytsearch par chanson, choix + statut)
  python audio.py telecharger -> data/pubs_parfums/audio/<k>.wav (60 s au milieu du morceau, chansons « ok »)
  python audio.py clap        -> data/pubs_parfums/clap.npy + clap_ids.txt (<= 6 extraits de 10 s, moyenne, normalisé)
L'audio sert seulement au calcul des vecteurs CLAP ; il n'est ni rapatrié ni partagé.
"""
import os
import re
import sys
import json
import time
import math
import subprocess
import unicodedata
import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
B = "/data1/mcolin006/odeur-musique"
D = f"{B}/data/pubs_parfums"
YTDLP = "/data1/mcolin006/conda/envs/odeur/bin/yt-dlp"
COOKIES = os.path.expanduser("~/.secrets/yt_cookies.txt")
EXTRAIT = 60  # secondes gardées au milieu du morceau
os.makedirs(f"{D}/audio", exist_ok=True)


def mots(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return [m for m in re.split(r"[^a-z0-9]+", s) if m]


def paires():
    cur = pd.read_csv(f"{ICI}/curation.csv", keep_default_na=False)
    cor = pd.read_csv(f"{ICI}/correspondances.csv", keep_default_na=False)
    brut = pd.read_csv(f"{D}/pubs_brut.csv", keep_default_na=False)
    p = cur.merge(cor, on=["marque", "parfum"], how="inner")
    p = p.join(brut[["source", "url", "annee", "titre_pub"]], on="ligne")
    # une chanson = (artiste, titre) normalisés ; une paire = (id parfum, chanson), sans doublon entre sources
    p["chanson_id"] = ["_".join(mots(t)[:8]) for t in p.chanson]
    # même titre, artistes différents (« Runaway » des Yeah Yeah Yeahs et de Kanye West) : on ajoute l'artiste
    # aux suivants (le premier garde son nom, déjà utilisé par recherche.csv)
    for c, g in p.groupby("chanson_id"):
        arts = list(dict.fromkeys(mots(a)[0] for a in g.artiste))
        for a in arts[1:]:
            k = g.index[[mots(x)[0] == a for x in g.artiste]]
            p.loc[k, "chanson_id"] = c + "_" + "_".join(mots(p.loc[k[0], "artiste"])[:3])
    p = p.drop_duplicates(["id", "chanson_id"])
    print(len(cur), "pubs gardées à la main ;", len(p), "paires reliées à unifie/ ;",
          p.id.nunique(), "parfums ;", p.chanson_id.nunique(), "chansons")
    p.to_csv(f"{D}/paires.csv", index=False)


def note(titre_video, chaine, duree, artiste, chanson):
    """Score de correspondance d'une vidéo : tous les mots du titre de la chanson dans le titre de la vidéo,
    au moins un mot de l'artiste (titre ou chaîne), durée de 1 à 12 min, pas de reprise / karaoké / live."""
    tv, ch = set(mots(titre_video)), set(mots(chanson))
    ar = {m for m in mots(artiste) if m not in {"the", "feat", "and", "ft"}}
    tc = tv | set(mots(chaine))
    ok_titre = len(ch & tv) / max(1, len(ch))
    ok_artiste = len(ar & tc) > 0
    mauvais = {"karaoke", "cover", "instrumental", "lyrics", "8d", "slowed", "reverb", "tutorial", "reaction"} - ch
    bad = len(mauvais & tv) > 0
    ok_duree = duree is not None and 60 <= duree <= 720
    s = ok_titre + ok_artiste - bad + 0.5 * ok_duree
    statut = "ok" if ok_titre == 1 and ok_artiste and not bad and ok_duree else "doute"
    return s, statut


def chercher():
    p = pd.read_csv(f"{D}/paires.csv", keep_default_na=False)
    ch = p.drop_duplicates("chanson_id")
    fichier = f"{D}/recherche.csv"
    faits = pd.read_csv(fichier, keep_default_na=False) if os.path.exists(fichier) else pd.DataFrame()
    lignes = faits.to_dict("records")
    deja = set(faits.chanson_id) if len(faits) else set()
    for _, r in ch.iterrows():
        if r.chanson_id in deja:
            continue
        q = f'ytsearch5:{r.artiste} {r.chanson}'
        out = subprocess.run([YTDLP, "--cookies", COOKIES, "--flat-playlist", "-J", "--no-warnings", q],
                             capture_output=True, text=True).stdout
        time.sleep(2)
        try:
            res = json.loads(out).get("entries", [])
        except json.JSONDecodeError:
            res = []
        best = None
        for e in res:
            s, statut = note(e.get("title", ""), e.get("channel") or e.get("uploader") or "", e.get("duration"),
                             r.artiste, r.chanson)
            if best is None or s > best[0]:
                best = (s, statut, e)
        if best is None:
            lignes.append({"chanson_id": r.chanson_id, "artiste": r.artiste, "chanson": r.chanson, "statut": "rien",
                           "video": "", "titre_video": "", "chaine": "", "duree": ""})
        else:
            s, statut, e = best
            lignes.append({"chanson_id": r.chanson_id, "artiste": r.artiste, "chanson": r.chanson, "statut": statut,
                           "video": e.get("id", ""), "titre_video": e.get("title", ""),
                           "chaine": e.get("channel") or e.get("uploader") or "", "duree": e.get("duration") or ""})
        print(lignes[-1]["statut"], "|", r.artiste, "-", r.chanson, "->", lignes[-1]["titre_video"],
              lignes[-1]["duree"], flush=True)
        pd.DataFrame(lignes).to_csv(fichier, index=False)


def telecharger():
    rech = pd.read_csv(f"{D}/recherche.csv", keep_default_na=False)
    for _, r in rech[rech.statut == "ok"].iterrows():
        sortie = f"{D}/audio/{r.chanson_id}.wav"
        if os.path.exists(sortie):
            continue
        d = float(r.duree)
        debut = max(0.0, d / 2 - EXTRAIT / 2)
        subprocess.run([YTDLP, "-q", "--no-warnings", "--cookies", COOKIES, "--sleep-requests", "1",
                        "--sleep-interval", "2", "-f", "ba[ext=m4a]/ba", "-x",  # m4a : certains flux opus (iamf) cassent ffmpeg "--audio-format", "wav",
                        "--download-sections", f"*{debut:.0f}-{min(d, debut + EXTRAIT):.0f}",
                        "-o", f"{D}/audio/{r.chanson_id}.%(ext)s", f"https://youtu.be/{r.video}"])
        print(("ok " if os.path.exists(sortie) else "ÉCHEC ") + r.chanson_id, flush=True)
        time.sleep(1.5)


def clap():
    sys.path.insert(0, f"{ICI}/../features")
    import audio_clap as ac  # mêmes fonctions que l'éval : decode, mel, modèle, embed
    from transformers import ClapFeatureExtractor
    ac.fe = ClapFeatureExtractor.from_pretrained(ac.MODELE)
    model = ac.charge_modele()
    rejets = {l.strip() for l in open(f"{ICI}/rejets_manuels.txt") if l.strip() and not l.startswith("#")}
    ids, vecs = [], []
    for f in sorted(os.listdir(f"{D}/audio")):
        if not f.endswith(".wav") or f[:-4] in rejets:
            continue
        chemin = f"{D}/audio/{f}"
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                  chemin], capture_output=True, text=True).stdout.strip() or 0)
        n = min(6, max(1, math.ceil(d / ac.DUREE)))  # comme prepare_eval
        res = [ac.mel(x) for x in (ac.decode(chemin, float(t)) for t in np.linspace(0, max(0.0, d - ac.DUREE), n))
               if len(x) >= ac.SR // 2]
        if not res:
            print("échec", f)
            continue
        e = ac.embed(model, res).mean(0)
        vecs.append(e / np.linalg.norm(e))
        ids.append(f[:-4])
    np.save(f"{D}/clap.npy", np.array(vecs, dtype=np.float32))
    open(f"{D}/clap_ids.txt", "w").write("\n".join(ids) + "\n")
    print(len(ids), "chansons ->", f"{D}/clap.npy")


if __name__ == "__main__":
    {"paires": paires, "chercher": chercher, "telecharger": telecharger, "clap": clap}[sys.argv[1]]()
