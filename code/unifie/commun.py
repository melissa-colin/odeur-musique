"""Constantes et outils partagés du dataset unifié (unifie/).

Conventions :
- un élément = un ID `<PREFIXE>-<id>` en ASCII [A-Za-z0-9_-] ;
- un dossier par modalité, même nom de fichier pour un même élément (`audio/DEAM-2.mp3`,
  `texte/DEAM-2.txt`, `valence_arousal/DEAM-2.json`) ; fichier absent = donnée absente.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

BASE = Path("/data1/mcolin006/odeur-musique")
DATA = BASE / "data"
DERIVED = DATA / "derived"
OUT = BASE / "unifie"
CACHE = OUT / ".cache"
FFMPEG = Path("/data1/mcolin006/conda/envs/odeur/bin/ffmpeg")
PREP = BASE / "code/prep"  # code de pré-traitement (fiches, lexique NRC) : importé en lecture seule
if str(PREP) not in sys.path:
    sys.path.insert(0, str(PREP))

N_JOBS = 14  # ≤ 16 processus (machine partagée)

# ---------------------------------------------------------------------------
# Préfixes d'ID (source brute -> préfixe court et stable)
# ---------------------------------------------------------------------------
PREFIXE_MUSIQUE = {
    "song_describer": "SONGDESC", "musiccaps": "MUSICCAPS", "wikimute": "WIKIMUTE",
    "magnatagatune": "MTT", "mtg_jamendo": "MTG", "jamendomaxcaps": "JMC", "cal500": "CAL500",
    "merge": "MERGE", "mirex_like": "MIREX", "4q": "4Q", "emotify": "EMOTIFY", "emid": "EMID",
    "soundtracks": "SOUNDTRACKS", "deam": "DEAM", "pmemo": "PMEMO", "merp": "MERP",
}
PREFIXE_EVAL = {
    "diatonic_scent_imagery": "DIATONIC", "seeing_scent_in_sound": "SEEINGSCENT",
    "taste_affect": "TASTEAFFECT", "sonic_seasoning": "SONICSEAS", "crosscultural_taste": "CROSSCULT",
}
PREFIXE_ODEUR = {"parfum": "PARFUM", "molecule": "MOL", "matiere": "MATIERE", "odeur_nommee": "ODEUR"}

# Code de source (colonne `sources` de l'index et table des droits) pour les sources d'odeurs
CODE_SOURCE_ODEUR = {
    "parfumo": "PARFUMO", "perfume_dataset": "PERFUME_DATASET", "scento": "SCENTO",
    "scento_matieres": "SCENTO", "kaggle_luckyscent": "LUCKYSCENT", "doevent_perfume": "DOEVENT",
    "perfume_occasion": "PERFUME_OCCASION", "goodscents": "GOODSCENTS", "leffingwell": "LEFFINGWELL",
    "arctander_1960": "ARCTANDER", "aromadb": "AROMADB", "flavordb": "FLAVORDB",
    "flavornet": "FLAVORNET", "ifra_2019": "IFRA", "sigma_2014": "SIGMA", "sharma_2021a": "SHARMA",
    "dravnieks_1985": "DRAVNIEKS", "keller_2016": "KELLER", "snitz_2019": "SNITZ", "ma_2021": "MA",
    "arshamian_2022": "ARSHAMIAN", "moss2016": "MOSS", "dejou2026": "DEJOU",
}

# ---------------------------------------------------------------------------
# Priorité dans un groupe de doublons (du plus prioritaire au moins prioritaire).
# L'élément prend l'ID, l'audio et la V/A humaine du premier membre (dans cet ordre) qui a un audio.
#  1. V/A humaine d'abord (MERGE, DEAM, PMEMO, MERP, SOUNDTRACKS) ;
#  2. JMC avant SONGDESC : l'audio JMC est la piste entière, alignée avec les légendes horodatées
#     (Song Describer = extrait de 2 min) ;
#  3. MTG en dernier : les IDs déjà attribués ne changent pas quand l'audio MTG-Jamendo arrive.
# ---------------------------------------------------------------------------
PRIORITE_MUSIQUE = ["MERGE", "DEAM", "PMEMO", "MERP", "SOUNDTRACKS", "EMOTIFY", "JMC", "SONGDESC",
                    "MUSICCAPS", "WIKIMUTE", "MTT", "CAL500", "EMID", "4Q", "MIREX", "MTG"]
# Éval : jeux d'origine avant leurs reprises dans Sonic Seasoning
PRIORITE_EVAL = ["DIATONIC", "SEEINGSCENT", "TASTEAFFECT", "CROSSCULT", "SONICSEAS"]

# ---------------------------------------------------------------------------
# Droits (statut des slides) ; élément multi-sources = statut le plus restrictif
# ---------------------------------------------------------------------------
NIVEAUX_DROITS = ["publiable", "non commercial", "en partie", "à vérifier", "à retirer"]
_DROITS = {
    "publiable": "WIKIMUTE DEAM MERP SCENTO KELLER MOSS DEJOU DIATONIC CROSSCULT",
    "non commercial": "SONGDESC MTT MTG JMC EMID ARCTANDER FLAVORDB SONICSEAS",
    "en partie": "MUSICCAPS MERGE PMEMO TASTEAFFECT",
    "à vérifier": "EMOTIFY SHARMA IFRA AROMADB FLAVORNET MA SNITZ ARSHAMIAN DOEVENT SEEINGSCENT",
    "à retirer": "PARFUMO GOODSCENTS LEFFINGWELL SIGMA DRAVNIEKS LUCKYSCENT CAL500 MIREX 4Q "
                 "SOUNDTRACKS PERFUME_DATASET",
}
DROITS = {code: niv for niv, codes in _DROITS.items() for code in codes.split()}
DROIT_INCONNU = "à vérifier"  # source absente de la table (ex. PERFUME_OCCASION)


def droits(codes) -> str:
    rangs = [NIVEAUX_DROITS.index(DROITS.get(c, DROIT_INCONNU)) for c in codes]
    return NIVEAUX_DROITS[max(rangs)] if rangs else DROIT_INCONNU


# ---------------------------------------------------------------------------
# IDs, split
# ---------------------------------------------------------------------------
_NON_ASCII = re.compile(r"[^A-Za-z0-9_-]+")


def nettoie_id(x: str) -> str:
    x = _NON_ASCII.sub("_", str(x)).strip("_")
    return x or "x"


def ids_uniques(locaux: list[str]) -> list[str]:
    """Nettoie une liste d'identifiants locaux ; les collisions reçoivent un suffixe _2, _3…
    (dans l'ordre trié des identifiants bruts, donc stable d'un lancement à l'autre)."""
    out = {}
    vus: dict[str, int] = {}
    for brut in sorted(set(locaux)):
        b = nettoie_id(brut)
        if b in vus:
            vus[b] += 1
            b2 = f"{b}_{vus[b]}"
            while b2 in vus:
                vus[b] += 1
                b2 = f"{b}_{vus[b]}"
            vus[b2] = 1
            out[brut] = b2
        else:
            vus[b] = 1
            out[brut] = b
    return [out[x] for x in locaux]


def split_de(id_: str) -> str:
    """Tirage déterministe 90/5/5 sur le sha1 de l'ID de l'élément (les alias suivent l'élément)."""
    h = int(hashlib.sha1(id_.encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 90 else ("val" if h < 95 else "test")


# ---------------------------------------------------------------------------
# Fiches texte (format de code/prep : "sensory: …. emotion: …. valence x, arousal y")
# ---------------------------------------------------------------------------
_VA_FIN = re.compile(r"(?:^|\.\s+)valence\s+-?\d+(?:\.\d+)?,\s*arousal\s+-?\d+(?:\.\d+)?\s*$")


def retire_va(fiche: str) -> str:
    return _VA_FIN.sub("", str(fiche or "")).strip()


def decoupe_fiche(fiche: str) -> tuple[str, list[str]]:
    """(partie sensory, mots d'émotion) d'une fiche SANS V/A."""
    f = str(fiche or "").strip()
    emo: list[str] = []
    if f.startswith("emotion: "):
        sens, emo_txt = "", f[len("emotion: "):]
    elif ". emotion: " in f:
        sens, emo_txt = f.rsplit(". emotion: ", 1)
    else:
        sens, emo_txt = f, ""
    if emo_txt:
        emo = [w.strip() for w in emo_txt.rstrip(".").split(",") if w.strip()]
    if sens.startswith("sensory: "):
        sens = sens[len("sensory: "):]
    return sens.strip(), emo


def compose_fiche(sensory: list[str], emotion: list[str]) -> str:
    sens = []
    for s in sensory:
        s = s.strip().rstrip(".")
        if s and s not in sens:
            sens.append(s)
    emo = []
    for e in emotion:
        if e and e not in emo:
            emo.append(e)
    parts = []
    if sens:
        parts.append("sensory: " + "; ".join(sens))
    if emo:
        parts.append("emotion: " + ", ".join(emo[:15]))
    return ". ".join(parts)


# ---------------------------------------------------------------------------
# Divers
# ---------------------------------------------------------------------------
def sha1_fichier(path: str | os.PathLike, bloc: int = 1 << 22) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(bloc)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def est_nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def jdump(x) -> str:
    return json.dumps(x, ensure_ascii=False)


def ecrit_si_change(path: Path, contenu: str) -> bool:
    """Écrit le fichier seulement si son contenu change (relance rapide). Renvoie True si écrit."""
    try:
        with open(path, encoding="utf-8") as f:
            if f.read() == contenu:
                return False
    except FileNotFoundError:
        pass
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(contenu)
    os.replace(tmp, path)
    return True


# ---------------------------------------------------------------------------
# « unifie/ fait foi » : fichiers audio déjà matérialisés et corbeille
# ---------------------------------------------------------------------------
# Les fichiers bruts de data/ peuvent être supprimés après extraction (NETTOYAGE.md). Un membre dont
# l'audio d'origine a disparu reste « avec audio » si son fichier existe dans unifie/audio,
# unifie/eval/audio ou unifie/.corbeille/ (il y est alors restauré). Les audios ne sont JAMAIS
# supprimés par build.py : les fichiers en trop vont dans unifie/.corbeille/<date>/<dossier>/.
CORBEILLE = OUT / ".corbeille"
_FICHIERS: dict[str, set[str]] = {}
_CORB: dict[str, dict[str, str]] | None = None


def dossier_audio(cote: str) -> str:
    return "eval/audio" if cote == "eval" else "audio"


def fichiers_unifie(dossier: str, rafraichir: bool = False) -> set[str]:
    """Noms des fichiers (non vides) d'un dossier de unifie/ (lu une fois, mis en cache)."""
    if rafraichir or dossier not in _FICHIERS:
        noms = set()
        try:
            for f in os.scandir(OUT / dossier):
                if f.is_file() and f.stat().st_size > 0 and not f.name.endswith(".tmp"):
                    noms.add(f.name)
        except FileNotFoundError:
            pass
        _FICHIERS[dossier] = noms
    return _FICHIERS[dossier]


def corbeille(rafraichir: bool = False) -> dict[str, dict[str, str]]:
    """dossier -> {nom: chemin le plus récent} pour unifie/.corbeille/<date>/<dossier>/<nom>."""
    global _CORB
    if _CORB is None or rafraichir:
        _CORB = {}
        if CORBEILLE.exists():
            for date in sorted(os.listdir(CORBEILLE)):  # ordre chronologique : la plus récente gagne
                for d in ("audio", "eval/audio"):
                    p = CORBEILLE / date / d
                    if p.is_dir():
                        for f in os.scandir(p):
                            if f.is_file() and f.stat().st_size > 0:
                                _CORB.setdefault(d, {})[f.name] = f.path
    return _CORB


def dans_unifie(cote: str, nom: str) -> bool:
    """Le fichier audio `nom` existe dans unifie/ (ou dans sa corbeille, d'où il peut être restauré)."""
    d = dossier_audio(cote)
    return nom in fichiers_unifie(d) or nom in corbeille().get(d, {})


def restaure(dst: Path) -> bool:
    """Remet dst en place depuis la corbeille si besoin. True si dst existe à la fin."""
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return True
    d = os.path.relpath(dst.parent, OUT)
    src = corbeille().get(d, {}).get(dst.name)
    if src and os.path.exists(src):
        os.replace(src, dst)
        fichiers_unifie(d).add(dst.name)
        corbeille()[d].pop(dst.name, None)
        print(f"[corbeille] restauré {d}/{dst.name}", flush=True)
        return True
    return False


def met_a_la_corbeille(path: str | os.PathLike, dossier: str, date: str) -> None:
    dest = CORBEILLE / date / dossier
    dest.mkdir(parents=True, exist_ok=True)
    os.replace(path, dest / os.path.basename(path))


_MOTS_VA = re.compile(r"\b(valence|arousal)\b", re.I)


def masque_cibles(texte: str, familles: dict | None) -> tuple[str, int]:
    """Retire d'un texte d'entrée les mots « valence »/« arousal » (-> « excitement » / supprimé) et les
    libellés EXACTS en plusieurs mots des familles de l'élément (libellé de roue, sous-famille doevent,
    famille Scento…). Les mots de famille isolés (« floral », « woody » dans les notes) restent : ce
    sont de vraies notes (fuite douce documentée). Renvoie (texte, nombre de remplacements)."""
    n = 0
    texte, k = _MOTS_VA.subn(lambda m: "excitement" if m.group(1).lower() == "arousal" else "", texte)
    n += k
    labels = []
    for d in (familles or {}).values():
        if isinstance(d, dict):
            labels += [v for v in d.values() if isinstance(v, str) and " " in v.strip()]
    for lab in sorted(set(labels), key=len, reverse=True):
        texte, k = re.subn(r"(?<![a-z])" + re.escape(lab) + r"(?![a-z])", "", texte, flags=re.I)
        n += k
    if n:
        texte = re.sub(r"\s+([,.;])", r"\1", re.sub(r"[ ]{2,}", " ", texte)).strip()
    return texte, n
