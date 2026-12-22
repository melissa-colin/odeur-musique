"""Collecte des chansons de pubs de parfum (sites publics, sans compte).

Sources :
  - adbreakanthems.com/sector/perfume/ (pages 1 à 7, puis chaque pub : « Music Title » / « Artist »)
  - tvadmusic.co.uk : recherche WordPress publique (wp-json, mots perfume, fragrance...), « Music: Artiste – Titre »
Poli : un seul fil, 1,5 s entre deux requêtes, robots.txt respecté (adbreakanthems interdit /page/ à la racine
seulement, /sector/perfume/page/N/ est autorisé), User-Agent honnête.

À lancer sur le PC (deepeirb n'atteint pas adbreakanthems.com) :
  conda run -n dev python collecte.py --sortie pubs_brut.csv
Sortie : titre_pub, chanson, artiste, annee, source, url, extrait (texte de la page, pour les notes)
Le choix marque / parfum est fait ensuite à la main (curation.csv), voir journal/07_pubs_parfums.md.
"""
import re
import csv
import html
import time
import argparse
import urllib.robotparser
import requests

UA = "odeur-musique/0.1 (projet de cours ENSEIRB-MATMECA, une requete toutes les 1,5 s)"
S = requests.Session()
S.headers["User-Agent"] = UA
ROBOTS = {}


def autorise(url):
    site = "/".join(url.split("/")[:3])
    if site not in ROBOTS:
        rp = urllib.robotparser.RobotFileParser()
        rp.parse(S.get(site + "/robots.txt", timeout=30).text.splitlines())  # avec notre User-Agent
        ROBOTS[site] = rp
    return ROBOTS[site].can_fetch(UA, url)


def get(url):
    assert autorise(url), f"interdit par robots.txt : {url}"
    for essai in range(3):  # le site met parfois du temps à répondre : on réessaie après une pause
        time.sleep(1.5 + 10 * essai)
        try:
            r = S.get(url, timeout=30)
            break
        except requests.exceptions.RequestException:
            if essai == 2:
                raise
    r.raise_for_status()
    return r


def texte(h):
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h))).strip()


def adbreakanthems():
    base = "https://adbreakanthems.com/sector/perfume/"
    liens = []
    for page in range(1, 20):
        try:
            h = get(base if page == 1 else f"{base}page/{page}/").text
        except requests.HTTPError:
            break
        h = h.split('class="col-md-4 hidden-xs hidden-sm sidebar"')[0]  # sans la colonne de droite
        h = h.split('id="main-content"')[-1]
        nv = re.findall(r'<h3><a href="(https://adbreakanthems.com/adverts/[^"]+)">', h)
        if not nv:
            break
        liens += [l for l in nv if l not in liens]
        print("adbreakanthems page", page, len(nv))
    lignes = []
    for url in liens:
        h = get(url).text
        if "/sector/perfume/" not in h:
            continue
        titre = texte(re.search(r"<title>(.*?)</title>", h, re.S).group(1)).split(" UK TV Advert")[0]
        mt = re.findall(r"<li>Music Title:\s*(.*?)</li>", h)
        ar = re.findall(r"<li>Artist:\s*(.*?)</li>", h)
        date = re.search(r"ORIGINAL AIR DATE\s*([^|<]+)", h)
        annee = re.search(r"(19|20)\d\d", date.group(1)).group(0) if date else ""
        corps = re.search(r'<meta name="description" content="([^"]*)"', h)
        for k in range(max(len(mt), 1)):
            lignes.append({"titre_pub": titre, "chanson": texte(mt[k]) if k < len(mt) else "",
                           "artiste": texte(ar[k]) if k < len(ar) else "", "annee": annee,
                           "source": "adbreakanthems", "url": url,
                           "extrait": texte(corps.group(1))[:400] if corps else ""})
        print(titre, "|", lignes[-1]["artiste"], "-", lignes[-1]["chanson"])
    return lignes


MOTS = ["perfume", "fragrance", "parfum", "eau de", "cologne", "scent", "pour homme", "eau de toilette"]
PARFUMS = re.compile(r"perfume|fragrance|parfum|eau de|cologne|scent|pour homme|toilette", re.I)


def tvadmusic():
    vus, lignes = set(), []
    for mot in MOTS:
        for page in range(1, 10):
            r = get(f"https://www.tvadmusic.co.uk/wp-json/wp/v2/posts?search={mot}&per_page=100&page={page}"
                    "&_fields=id,link,title,date,content")
            posts = r.json()
            for p in posts:
                if p["id"] in vus:
                    continue
                vus.add(p["id"])
                corps = texte(p["content"]["rendered"])
                titre = texte(p["title"]["rendered"])
                m = re.search(r"Music:\s*(.{3,120}?)\s+(?:iTunes|Amazon|Spotify|Download|Buy)", corps)
                if not m or not PARFUMS.search(titre + " " + corps[:600]):
                    continue
                musique = m.group(1)
                if " – " in musique:
                    artiste, chanson = musique.split(" – ", 1)
                elif " - " in musique:
                    artiste, chanson = musique.split(" - ", 1)
                else:
                    artiste, chanson = "", musique
                lignes.append({"titre_pub": titre, "chanson": chanson.strip(), "artiste": artiste.strip(),
                               "annee": p["date"][:4], "source": "tvadmusic", "url": p["link"],
                               "extrait": corps[:600]})
            if int(r.headers.get("X-WP-TotalPages", 1)) <= page:
                break
        print("tvadmusic", mot, len(lignes))
    return lignes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sortie", default="pubs_brut.csv")
    a = ap.parse_args()
    lignes = adbreakanthems() + tvadmusic()
    with open(a.sortie, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    print(len(lignes), "lignes ->", a.sortie)
