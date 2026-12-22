"""Relie chaque parfum des pubs (curation.csv) aux fiches PARFUM-* de unifie/ par nom normalisé.

  python relier.py            -> candidats.txt (5 meilleurs candidats par parfum, pour choisir à la main)
Règle : on garde les IDs qui contiennent tous les mots de la marque (ou d'un de ses alias) ET tous les mots
du nom du parfum ; score = nombre de mots en trop (0 = correspondance exacte). Le choix final est fait à la
main dans correspondances.csv (vérifié sur les textes).
"""
import re
import csv
import unicodedata
import pandas as pd

U = "/data1/mcolin006/odeur-musique/unifie"
ALIAS = {"yves saint laurent": ["yves saint laurent", "ysl"], "mugler": ["mugler", "thierry mugler"],
         "paco rabanne": ["paco rabanne", "rabanne"], "dolce & gabbana": ["dolce gabbana"],
         "giorgio armani": ["giorgio armani", "armani"], "hugo boss": ["hugo boss", "boss"],
         "chloé": ["chloe"], "tiffany & co.": ["tiffany"], "estée lauder": ["estee lauder"],
         "lancôme": ["lancome"], "zadig & voltaire": ["zadig voltaire"], "david beckham": ["beckham"]}
VIDES = {"eau", "de", "parfum", "toilette", "the", "by", "le", "la", "l", "pour"}


def mots(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().replace("°", "")
    return [m for m in re.split(r"[^a-z0-9]+", s) if m]


ids = pd.read_csv(f"{U}/index.csv", usecols=["id", "split", "texte"], keep_default_na=False)
ids = ids[ids.id.str.startswith("PARFUM-") & (ids.texte.astype(str) == "True")]  # il faut une fiche texte
tok = {i: mots(i[7:]) for i in ids.id}
split = dict(zip(ids.id, ids.split))

with open("candidats.txt", "w") as out:
    vus = set()
    for r in csv.DictReader(open("curation.csv", encoding="utf-8")):
        cle = (r["marque"], r["parfum"])
        if cle in vus:
            continue
        vus.add(cle)
        nom = [m for m in mots(r["parfum"]) if m not in VIDES] or mots(r["parfum"])
        cands = []
        for a in ALIAS.get(r["marque"].lower(), [r["marque"]]):
            ma = mots(a)
            for i, t in tok.items():
                if all(m in t for m in ma) and all(m in t for m in nom):
                    cands.append((len(t) - len(ma) - len(nom), i))
        cands = sorted(set(cands))[:6]
        out.write(f"## {r['marque']} | {r['parfum']}\n")
        for s, i in cands:
            out.write(f"   {s:2d} {i} ({split[i]})\n")
print("-> candidats.txt")
