"""Démo : une requête (audio, texte, SMILES ou id) -> c (familles, valence, arousal), les odeurs et musiques les plus
proches dans l'espace commun z, et en option une musique générée par MusicGen.

Sur le PC (conda, CPU suffit) ou sur deepeirb, depuis final/code/ :
  python demo.py --audio ../demo/exemples/DEAM-10.mp3               # audio (CLAP -> branche audio)
  python demo.py --texte "rose et vanille, doux"                     # texte d'odeur (bge -> branche texte)
  python demo.py --texte "calm piano ballad" --centre texte_musique  # texte de musique
  python demo.py --smiles "O=Cc1ccc(O)c(OC)c1"                       # molécule (Morgan -> branche molécule, RDKit)
  python demo.py --id MATIERE-vanilla                                # z déjà calculé (odeur ou musique de la démo)
Options : -k 5 (voisins par type) ; --generer (MusicGen, --duree 10, --nom, --graine) : pour une odeur, la règle
frais -> aigu, chaud -> grave (Mesz 2023) ajoute des mots de registre au prompt (--sans_regle_hauteur pour l'enlever) ;
--prompt propre (prompt construit depuis c seulement) ou voisins (tags des musiques voisines) ; --prompt_seul : affiche
le prompt sans générer ;
--regle_musique (requête audio) : odeurs voisines reclassées par la règle inverse aigu -> frais, grave -> chaud.
Le texte est encodé par bge, qui est anglais : quelques mots français courants sont traduits (FR_EN).
"""
import os
import re
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

import features
from modele import charger_modele, choisir_gpu

ICI = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(ICI)
MUSICGEN = "facebook/musicgen-small"
TYPES = [("parfum", "parfums"), ("molecule", "molécules"), ("matiere", "matières premières"), ("odeur", "odeurs nommées")]
FR_EN = {"rose": "rose", "vanille": "vanilla", "bois": "wood", "boisé": "woody", "fumé": "smoky", "fumée": "smoke",
         "cuir": "leather", "brûlé": "burnt", "agrumes": "citrus", "frais": "fresh", "fraîche": "fresh",
         "menthe": "mint", "doux": "soft sweet", "douce": "soft sweet", "sucré": "sweet", "citron": "lemon",
         "orange": "orange", "jasmin": "jasmine", "musc": "musk", "ambre": "amber", "épicé": "spicy",
         "poivre": "pepper", "cannelle": "cinnamon", "herbe": "grass", "vert": "green", "terre": "earth",
         "mousse": "moss", "mer": "sea", "marin": "marine", "fruité": "fruity", "fleur": "flower",
         "fleurs": "flowers", "floral": "floral", "poudré": "powdery", "encens": "incense", "miel": "honey",
         "café": "coffee", "chocolat": "chocolate", "lavande": "lavender", "pin": "pine", "et": "and",
         "avec": "with", "de": "of", "brûlée": "burnt", "pluie": "rain", "fumées": "smoke", "résine": "resin"}
# extraits qui ne sont pas de la musique (tutoriels, paroles, bruitages) : écartés des voisins musique
PAS_MUSIQUE = ("instruction", "tutorial", "talking", "speech", "sound effect", "footsteps", "crying", "narrat")

# Règle frais <-> aigu (Mesz 2023 : plus l'odeur est fraîche, plus la musique est aiguë). Score frais-chaud d'une
# odeur = somme des logits des familles fraîches - somme des chaudes, standardisé sur les odeurs de la démo.
FRAIS = ["Fresh", "Citrus", "Green", "Aquatic"]
CHAUD = ["Woody", "Oriental", "Gourmand", "Resinous", "Smoky", "Leathery"]
MOTS_HAUTEUR = {"frais": "very high register, flute, celesta, glockenspiel, high-pitched, bright, airy",
                "chaud": "bass register, cello, double bass, low-pitched, deep, dark"}
SEUIL = 0.5  # en écarts-types ; entre -0,5 et +0,5 : neutre, rien n'est ajouté au prompt
# règle inverse (musique -> odeur) : frais prédit de la musique = PENTE x hauteur standardisée
MU_H, SD_H = 58.108, 10.191  # hauteur moyenne (MIDI) des 49 398 musiques de la démo
PENTE = 0.70  # calée sur les musiques générées hors Mesz (étape 10)
BETA = 0.5  # choisi sur les 20 arômes de Mesz
N_RECLASSE = 50  # on ne reclasse que les 50 meilleurs cosinus
# prompt « propre » : 1 mot d'ambiance par famille très marquée (table du test d'écoute, sans mot de registre)
FAM_MOTS = {"Animal": "raw", "Aquatic": "flowing", "Chypre": "elegant", "Citrus": "sparkling", "Creamy": "smooth",
            "Earthy": "earthy", "Floral": "romantic", "Fougère": "rustic", "Fresh": "clean", "Fruity": "playful",
            "Gourmand": "cozy", "Green": "pastoral", "Leathery": "rugged", "Oriental": "sensual",
            "Powdery": "tender", "Resinous": "meditative", "Smoky": "hazy", "Spicy": "rich", "Sweet": "sweet",
            "Synthetic": "modern", "Woody": "organic"}


def logits(c):
    q = np.clip(np.asarray(c, dtype=np.float32), 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def score_frais(L, L_ref, fam):
    """> 0 : odeur fraîche, < 0 : chaude, en écarts-types des odeurs de référence L_ref (logits)."""
    f, ch = [fam.index(n) for n in FRAIS], [fam.index(n) for n in CHAUD]
    s = lambda x: x[..., f].sum(-1) - x[..., ch].sum(-1)
    return (s(L) - s(L_ref).mean()) / s(L_ref).std()


def hauteur_midi(y, sr=features.SR, fmin=50, fmax=2000):
    """Hauteur moyenne en MIDI : piptrack de librosa 0.10 réécrit en numpy (pic le plus fort entre 50 Hz et 2 kHz
    de chaque trame, interpolation parabolique, moyenne pondérée par la magnitude)."""
    n_fft, hop = 2048, 512
    y = np.pad(y.astype(np.float64), n_fft // 2)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    S = np.abs(np.fft.rfft(np.stack([y[i * hop:i * hop + n_fft] * w for i in range(1 + (len(y) - n_fft) // hop)], 1), axis=0))
    p2 = S ** 2
    p2[[0, -1]] *= 0.5
    rms = np.sqrt(2 * p2.sum(0) / n_fft ** 2)
    ok = rms > rms.max() * 1e-3  # trames non silencieuses
    if ok.sum() < 3:
        return np.nan
    a = S[2:] + S[:-2] - 2 * S[1:-1]
    b = (S[2:] - S[:-2]) / 2
    shift = np.zeros_like(S)
    shift[1:-1] = np.where(np.abs(b) >= np.abs(a), 0, -b / np.where(a == 0, 1, a))
    f = np.arange(S.shape[0]) * sr / n_fft
    Xs = S * (S > 0.1 * S.max(0))
    pic = np.zeros_like(S, dtype=bool)
    pic[1:-1] = (Xs[1:-1] > Xs[:-2]) & (Xs[1:-1] >= Xs[2:])
    pic[-1] = Xs[-1] > Xs[-2]
    pic &= ((f >= fmin) & (f < fmax))[:, None]
    pit = np.where(pic, (np.arange(S.shape[0])[:, None] + shift) * sr / n_fft, 0)
    mag = np.where(pic, S + 0.5 * np.gradient(S, axis=0) * shift, 0)
    j = mag.argmax(0)
    f0, poids = pit[j, np.arange(S.shape[1])], mag[j, np.arange(S.shape[1])]
    g = (f0 > 0) & ok
    if g.sum() == 0:
        return np.nan
    return float(np.average(12 * (np.log2(f0[g]) - np.log2(440.0)) + 69, weights=poids[g]))


def faire_prompt(legendes, c, n_tags=8):
    """Tags les plus fréquents dans les légendes des musiques voisines (avant « ; »), + 2 mots tirés de la V/A."""
    exclus = ("quality", "recording", "vocal", "voice", "singing", "lyrics", "noisy", "mono", "instrumental",
              "tempo", "sound effect", "tutorial", "instruction", "speech", "talking")
    compte = {}
    for leg in legendes:
        for t in leg.replace("sensory:", "").split(";")[0].split(","):
            t = t.strip().lower()
            if t and len(t.split()) <= 3 and not any(e in t for e in exclus):  # tags courts : genres, instruments
                compte[t] = compte.get(t, 0) + 1
    tags = sorted(compte, key=lambda t: -compte[t])[:n_tags]
    if c is not None:
        tags += ["bright" if c[21] > 0.5 else "dark", "energetic" if c[22] > 0.5 else "calm"]
    return ", ".join(tags)


def prompt_propre(rel, c, fam):
    """Prompt tiré de c seulement : base, V/A, puis au plus 2 familles à >= 1,5 écart-type de l'odeur moyenne."""
    top = [fam[i] for i in np.argsort(-rel[:21])[:2] if rel[i] >= 1.5]
    return ", ".join(["instrumental, no vocals, soft ambient piece",
                      "bright, warm and happy" if c[21] > 0.5 else "melancholic, dark",
                      "lively, fast" if c[22] > 0.5 else "calm, slow"] + [FAM_MOTS[f] for f in top])


p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--texte")
g.add_argument("--smiles")
g.add_argument("--audio")
g.add_argument("--id")
p.add_argument("--centre", default="parfum", choices=["parfum", "matiere", "odeur", "texte_musique", "texte_molecule"],
               help="type du texte --texte (sa moyenne sert au centrage)")
p.add_argument("-k", type=int, default=5)
p.add_argument("--generer", action="store_true")
p.add_argument("--duree", type=float, default=10.0)
p.add_argument("--nom")
p.add_argument("--graine", type=int)
p.add_argument("--prompt", default="propre", choices=["propre", "voisins"])  # défaut provisoire, choix à faire
p.add_argument("--prompt_seul", action="store_true")
p.add_argument("--sans_regle_hauteur", action="store_true")
p.add_argument("--regle_musique", action="store_true")
args = p.parse_args()

device = choisir_gpu()
mod, cfg = charger_modele(FINAL)  # petit modèle : sur CPU
fam = cfg["familles"]
V = np.load(f"{FINAL}/demo/vecteurs_odeurs.npz")
M = np.load(f"{FINAL}/demo/musiques.npz")
L_odeurs = logits(V["c"])

# ---------- 1. requête -> z centré et c
z = None  # z brut (pas pour un --id : seul le z centré est stocké)
if args.texte:
    t = "".join(FR_EN.get(m, m) for m in re.findall(r"\w+|\W+", args.texte.lower()))
    t = t if t.startswith("sensory:") else "sensory: " + t  # les fiches d'entraînement commencent ainsi
    titre, x, moy = f"texte « {t} »", torch.from_numpy(features.bge([t], device)), V[f"moy_{args.centre}"]
    z = mod.encoder("texte", x)[0]
elif args.smiles:
    fp = features.morgan(args.smiles)
    if fp is None:
        sys.exit(f"SMILES invalide : {args.smiles}")
    titre, x, moy = f"SMILES {args.smiles}", torch.from_numpy(fp).float()[None], V["moy_molecule"]
    z = mod.encoder("mol", x)[0]
elif args.audio:
    x = features.clap_fichier(args.audio, features.charger_clap(device))
    titre, x, moy = f"audio {args.audio}", torch.from_numpy(x).float()[None], V["moy_audio"]
    z = mod.encoder("audio", x)[0]
elif args.id in V["ids"]:
    j = int(np.where(V["ids"] == args.id)[0][0])
    titre, zc, c = f"id {args.id} ({V['types'][j]}) : {V['noms'][j][:110]}", V["z"][j].astype(np.float32), V["c"][j].astype(np.float32)
    logit_c = logits(c)
elif args.id in M["id"]:
    j = int(np.where(M["id"] == args.id)[0][0])
    titre, zc, c = f"id {args.id} (musique {M['source'][j]}) : {M['legende'][j][:110]}", M["z"][j].astype(np.float32), None
else:
    sys.exit(f"id inconnu : {args.id}")

with torch.no_grad():
    if z is not None:
        logit_c = mod.c(z[None])[0].numpy()
        c = 1 / (1 + np.exp(-logit_c))
        zc = F.normalize(z - torch.from_numpy(moy), dim=-1).numpy()

print(f"\n=== {titre}\n")
if c is None:
    print("c : non disponible pour une musique donnée par id")
else:
    # familles relatives : écart à la musique moyenne (requête audio) ou à l'odeur moyenne (sinon), en écarts-types
    cal = np.load(f"{FINAL}/demo/calibration_c.npz") if args.audio else {"moyenne": L_odeurs.mean(0), "ecart_type": L_odeurs.std(0) + 1e-6}
    rel = (logit_c - cal["moyenne"]) / cal["ecart_type"]
    print(f"c, familles relatives (écart à {'la musique' if args.audio else 'l’odeur'} moyenne, en écarts-types ; brut entre parenthèses) :")
    for i in np.argsort(-rel[:21])[:6]:
        print(f"  {fam[i]:<10s} {rel[i]:+5.1f}  ({c[i]:.2f})")
    print(f"  valence {c[21]:.2f}   arousal {c[22]:.2f}   (0 = négatif / calme, 1 = positif / énergique)")

# ---------- 2. règle inverse aigu -> frais (option, requête audio)
regle = args.regle_musique and args.audio
if regle:
    h = np.nanmean([hauteur_midi(y) for y in (features.decode(args.audio, d) for d in features.debuts(args.audio))
                    if len(y) >= features.SR // 2])
    frais_m = PENTE * (h - MU_H) / SD_H
    print(f"\nhauteur moyenne {h:.1f} MIDI -> frais prédit de la musique {frais_m:+.2f} (> 0 frais, < 0 chaud) ; "
          f"odeurs reclassées par cos - {BETA} x |frais musique - frais odeur|")

# ---------- 3. voisins de chaque type d'odeur
sim = V["z"].astype(np.float32) @ zc
for typ, nom in TYPES:
    r = np.where(V["types"] == typ)[0]
    ordre = np.argsort(-sim[r])
    if regle:
        sf = score_frais(L_odeurs[r], L_odeurs[r], fam)
        top = ordre[:N_RECLASSE]
        ordre = top[np.argsort(-(sim[r][top] - BETA * np.abs(frais_m - sf[top])))]
    print(f"\n{nom} les plus proches :")
    for q in ordre[:args.k]:
        print(f"  {sim[r[q]]:+.2f}  " + (f"[frais {sf[q]:+.1f}]  " if regle else "") + f"{V['ids'][r[q]]}  {V['noms'][r[q]][:110]}")

# ---------- 4. musiques voisines : score = cosinus - popularité (hubs), extraits non musicaux écartés
hub = np.load(f"{FINAL}/demo/musiques_hubs.npy")
pas_musique = np.array([any(m in str(l).lower() for m in PAS_MUSIQUE) for l in M["legende"]])
sim_m = M["z"].astype(np.float32) @ zc
idx = np.argsort(-(sim_m - hub - 10 * pas_musique))[:20]
print("\nmusiques les plus proches (score corrigé des hubs, cosinus affiché) :")
for j in idx[:args.k]:
    print(f"  {sim_m[j]:+.2f}  {M['id'][j][:60]}\n         {M['legende'][j][:200]}")

# ---------- 5. génération MusicGen (option)
if args.generer or args.prompt_seul:
    if args.prompt == "voisins" or c is None:  # sans c (musique donnée par id) : seulement les voisins
        args.prompt = "voisins"
        prompt = faire_prompt([M["legende"][j] for j in idx], c)
    else:
        prompt = prompt_propre(rel, c, fam)
    if not args.audio and c is not None and not args.sans_regle_hauteur:  # règle frais -> aigu : requêtes odeur
        s = float(score_frais(logit_c, L_odeurs, fam))
        mots = MOTS_HAUTEUR["frais"] if s > SEUIL else MOTS_HAUTEUR["chaud"] if s < -SEUIL else ""
        print(f"\nscore frais-chaud {s:+.2f} -> « {mots or 'neutre'} »")
        prompt = f"{prompt}, {mots}" if mots else prompt
    print(f"\nprompt MusicGen ({args.prompt}) : {prompt}")

if args.generer and not args.prompt_seul:
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    import scipy.io.wavfile
    proc = AutoProcessor.from_pretrained(MUSICGEN)
    mg = MusicgenForConditionalGeneration.from_pretrained(
        MUSICGEN, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()  # fp16 : tient dans 4 Go
    if args.graine is not None:
        torch.manual_seed(args.graine)
    t0 = time.time()
    with torch.no_grad():
        audio = mg.generate(**proc(text=[prompt], return_tensors="pt").to(device), do_sample=True, guidance_scale=3,
                            max_new_tokens=int(args.duree * mg.config.audio_encoder.frame_rate))
    sr = mg.config.audio_encoder.sampling_rate
    audio = audio[0, 0].float().cpu().numpy()
    nom = args.nom or re.sub(r"\W+", "_", args.texte or args.smiles or args.id or os.path.basename(args.audio))[:50]
    os.makedirs(f"{FINAL}/demo/generations", exist_ok=True)
    sortie = f"{FINAL}/demo/generations/{nom}.wav"
    scipy.io.wavfile.write(sortie, sr, (np.clip(audio, -1, 1) * 32767).astype(np.int16))
    print(f"généré en {time.time() - t0:.1f} s ({len(audio) / sr:.1f} s d'audio, {device}) -> {sortie}")
