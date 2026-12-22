"""Requête dans l'espace commun z, quelle que soit la modalité d'entrée -> c, voisins de tous les types, musique générée.

Depuis code/modele/, env conda `odeur` (torch + transformers + RDKit), par ex. sur deepeirb :
  nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u requete.py --texte "..."
  (sur le PC : conda run -n odeur python requete.py ...). Fichiers lus : <racine>/modele_final et <racine>/demo
  (PC) ou <racine>/resultats/modele_final et resultats/demo (deepeirb), choisis automatiquement.
Exemples :
  conda run -n odeur python requete.py --texte "rose, vanilla, soft"            # texte d'odeur (bge -> branche texte)
  conda run -n odeur python requete.py --texte "calm piano ballad" --centre texte_musique   # texte de musique
  conda run -n odeur python requete.py --smiles "O=Cc1ccc(O)c(OC)c1"            # molécule (Morgan -> branche mol)
  conda run -n odeur python requete.py --audio ../../demo/exemples/DEAM-10.mp3  # audio (CLAP -> branche audio)
  conda run -n odeur python requete.py --id MATIERE-vanilla                      # z déjà calculé (odeur ou musique)
Options : -k 5 (voisins par type), --generer (MusicGen, ~10 s, --duree, --nom), --decoder (sortie des décodeurs),
          --prompt "..." (force le prompt MusicGen), --sans_regle_hauteur (pas de mots de registre ajoutés au
          prompt ; par défaut, odeur fraîche -> « very high register, flute... », chaude -> « bass register, cello... », étape 10),
          --regle_musique (requête musique : voisins reclassés par aigu -> frais, grave -> chaud, étape 11 ; la
          hauteur, le score frais-chaud prédit de la musique et les familles par vote des parfums voisins sont
          toujours affichés).
Sorties : c (V/A et familles), puis les k plus proches parfums, molécules, matières premières, odeurs nommées
et musiques (demo/vecteurs_odeurs.npz et demo/musiques.npz). Avec --generer : demo/generations/<nom>.wav.

Comparaison entre modalités (comme demo.py / exporter_demo.py) : z_centré = normalize(z - moy_<type de la requête>),
les z stockés dans les .npz sont déjà centrés, puis produit scalaire.
Texte : bge-base-en-v1.5, pooling CLS + normalisation (= SentenceTransformer de texte_bge.py, sans instruction de
requête) ; les fiches d'entraînement commencent par « sensory: », on ajoute donc ce préfixe. bge est anglais :
écrire la requête en anglais (quelques mots français courants sont traduits, voir FR_EN).
"""
import os
import re
import sys
import ast
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from modele import charger_modele, choisir_gpu
import regle_musique as RM  # étape 11 : hauteur de la musique -> score frais-chaud, familles par vote des voisins

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(f"{ICI}/../..")
# PC : projet/modele_final et projet/demo ; deepeirb : odeur-musique/resultats/modele_final et resultats/demo
BASE = RACINE if os.path.isdir(f"{RACINE}/modele_final") else f"{RACINE}/resultats"
BGE = "BAAI/bge-base-en-v1.5"
MUSICGEN = "facebook/musicgen-small"
TYPES = [("parfum", "parfums"), ("molecule", "molécules"), ("matiere", "matières premières"), ("odeur", "odeurs nommées")]

# petit dictionnaire : bge est un modèle anglais, les fiches sont en anglais
FR_EN = {"rose": "rose", "vanille": "vanilla", "bois": "wood", "boisé": "woody", "fumé": "smoky", "fumée": "smoke",
         "cuir": "leather", "brûlé": "burnt", "agrumes": "citrus", "frais": "fresh", "fraîche": "fresh",
         "menthe": "mint", "doux": "soft sweet", "douce": "soft sweet", "sucré": "sweet", "citron": "lemon",
         "orange": "orange", "jasmin": "jasmine", "musc": "musk", "ambre": "amber", "épicé": "spicy",
         "poivre": "pepper", "cannelle": "cinnamon", "herbe": "grass", "vert": "green", "terre": "earth",
         "mousse": "moss", "mer": "sea", "marin": "marine", "fruité": "fruity", "fleur": "flower",
         "fleurs": "flowers", "floral": "floral", "poudré": "powdery", "encens": "incense", "miel": "honey",
         "café": "coffee", "chocolat": "chocolate", "lavande": "lavender", "pin": "pine", "et": "and",
         "avec": "with", "de": "of", "brûlée": "burnt", "pluie": "rain", "fumées": "smoke", "résine": "resin"}

# molécules connues pour lire les bits Morgan reconstruits (--decoder)
MOLS_CONNUES = {"vanilline": "O=Cc1ccc(O)c(OC)c1", "éthylvanilline": "CCOc1cc(C=O)ccc1O",
                "limonène": "CC1=CCC(CC1)C(=C)C", "linalol": "CC(C)=CCCC(C)(O)C=C", "géraniol": "CC(C)=CCC/C(C)=C/CO",
                "citral": "CC(C)=CCC/C(C)=C/C=O", "menthol": "CC(C)C1CCC(C)CC1O", "eugénol": "COc1cc(CC=C)ccc1O",
                "coumarine": "O=c1ccc2ccccc2o1", "gaïacol": "COc1ccccc1O", "phényléthanol": "OCCc1ccccc1",
                "indole": "c1ccc2[nH]ccc2c1", "scatole": "Cc1c[nH]c2ccccc12", "cis-3-hexénol": "CC/C=C\\CCO",
                "acétate d'isoamyle": "CC(C)CCOC(C)=O", "benzaldéhyde": "O=Cc1ccccc1", "butyrate d'éthyle": "CCCC(=O)OCC",
                "cinnamaldéhyde": "O=C/C=C/c1ccccc1", "salicylate de méthyle": "COC(=O)c1ccccc1O",
                "anéthole": "COc1ccc(/C=C/C)cc1", "bêta-ionone": "CC1=C(C(C)(C)CCC1)/C=C/C(C)=O", "p-crésol": "Cc1ccc(O)cc1"}


def morgan(smiles):
    """Empreinte de Morgan rayon 2, 2048 bits, comme code/features/molecule_morgan.py."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"SMILES invalide : {smiles}"
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return gen.GetFingerprintAsNumPy(mol).astype(np.float32)


def traduire(texte):
    mots = re.findall(r"\w+|\W+", texte.lower())
    return "".join(FR_EN.get(m, m) for m in mots)


def bge(textes, device):
    """bge-base-en-v1.5 : CLS + normalisation (config de pooling du modèle sur HF), comme texte_bge.py."""
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(BGE)
    enc = AutoModel.from_pretrained(BGE).to(device).eval()
    out = []
    for i in range(0, len(textes), 64):
        x = tok(textes[i:i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            out.append(F.normalize(enc(**x).last_hidden_state[:, 0].float(), dim=-1).cpu())
    del enc
    return torch.cat(out)


def clap_depuis_demo():
    """Récupère clap_audio() de demo.py sans exécuter son code de haut niveau (argparse + calcul)."""
    sys.path.insert(0, f"{ICI}/../features")
    arbre = ast.parse(open(f"{ICI}/demo.py", encoding="utf-8").read())
    garde = [n for n in arbre.body if isinstance(n, (ast.Import, ast.ImportFrom))
             or (isinstance(n, ast.FunctionDef) and n.name == "clap_audio")]
    g = {}
    exec(compile(ast.Module(body=garde, type_ignores=[]), "demo.py", "exec"), g)
    return g["clap_audio"]


def voisins(zc, Z, k, hub=None):
    """k plus proches voisins au cosinus. hub : « popularité » de chaque candidat, retirée du score
    (certaines musiques sont proches de tout : effets sonores, enregistrements bruités...)."""
    sim = Z @ zc
    score = sim if hub is None else sim - hub
    return np.argsort(-score)[:k], sim


PAS_MUSIQUE = ("instruction", "tutorial", "talking", "speech", "sound effect", "footsteps", "crying", "narrat")


def hubs_musiques(Zm, Zo, k=10, n=2000):
    """Pour chaque musique : cosinus moyen avec ses k odeurs les plus proches (parmi n odeurs tirées
    au hasard). Idée de CSLS : un candidat proche de toutes les requêtes est pénalisé."""
    o = Zo[np.random.default_rng(0).choice(len(Zo), min(n, len(Zo)), replace=False)]
    h = np.empty(len(Zm), np.float32)
    for i in range(0, len(Zm), 5000):
        s = Zm[i:i + 5000] @ o.T
        h[i:i + 5000] = np.sort(s, axis=1)[:, -k:].mean(1)
    return h


def mots_ambiance(v, a):
    """Valence/arousal prédites -> 2 mots simples pour MusicGen (seuils au milieu : 0,5)."""
    return ["bright" if v > 0.5 else "dark", "energetic" if a > 0.5 else "calm"]


def faire_prompt(legendes, v, a, n_tags=8):
    """Tags les plus fréquents dans les légendes des musiques voisines (partie avant « ; »),
    + mots d'ambiance tirés de valence/arousal. Le vote sur plusieurs voisins lisse le bruit d'un seul."""
    exclus = ("quality", "recording", "vocal", "voice", "singing", "lyrics", "noisy", "mono", "instrumental",
              "tempo", "sound effect", "tutorial", "instruction", "speech", "talking")
    compte = {}
    for leg in legendes:
        for t in leg.replace("sensory:", "").split(";")[0].split(","):
            t = t.strip().lower()
            if t and len(t.split()) <= 3 and not any(e in t for e in exclus):  # tags courts = genres, instruments
                compte[t] = compte.get(t, 0) + 1
    tags = sorted(compte, key=lambda t: -compte[t])[:n_tags]
    return ", ".join(tags + mots_ambiance(v, a))


# règle de hauteur (étape 10) : correspondance humaine de Mesz et al. 2023, plus l'odeur est fraîche, plus la
# musique est aiguë. Score frais-chaud tiré des familles prédites (logits), standardisé sur toutes les odeurs.
FRAIS = ["Fresh", "Citrus", "Green", "Aquatic"]
CHAUD = ["Woody", "Oriental", "Gourmand", "Resinous", "Smoky", "Leathery"]
# formulation « forte » (registre + instruments) : la seule des 3 testées qui sort aussi les requêtes fraîches plus
# aiguës que les chaudes hors Mesz (« high-pitched, bright, light, airy » seul : effet faible, cf. 10_generation_hauteur.md)
MOTS_HAUTEUR = {"frais": "very high register, flute, celesta, glockenspiel, high-pitched, bright, airy",
                "chaud": "bass register, cello, double bass, low-pitched, deep, dark"}
SEUIL_HAUTEUR = 0.5  # en écarts-types ; entre -0,5 et +0,5 : neutre, rien n'est ajouté


def score_frais(logit_c, logits_odeurs, fam):
    """(somme des logits FRAIS - somme des logits CHAUD), standardisé sur les odeurs de la démo (> 0 = frais)."""
    f, ch = [fam.index(n) for n in FRAIS], [fam.index(n) for n in CHAUD]
    s = lambda L: L[..., f].sum(-1) - L[..., ch].sum(-1)
    tous = s(logits_odeurs)
    return float((s(logit_c) - tous.mean()) / tous.std())


def mots_hauteur(score, mots=MOTS_HAUTEUR, seuil=SEUIL_HAUTEUR):
    return mots["frais"] if score > seuil else mots["chaud"] if score < -seuil else ""


p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--texte")
g.add_argument("--smiles")
g.add_argument("--audio")
g.add_argument("--id")
p.add_argument("--centre", default="parfum", choices=["parfum", "matiere", "odeur", "texte_musique", "texte_molecule"],
               help="type de texte de la requête --texte (moyenne utilisée pour le centrage)")
p.add_argument("-k", type=int, default=5)
p.add_argument("--generer", action="store_true")
p.add_argument("--duree", type=float, default=10.0)
p.add_argument("--nom")
p.add_argument("--prompt")
p.add_argument("--sans_regle_hauteur", action="store_true",
               help="prompt MusicGen sans les mots de registre (aigu si odeur fraîche, grave si chaude) ; "
                    "désactive aussi --regle_musique")
p.add_argument("--regle_musique", action="store_true",
               help="requête musique (--audio, ou --id d'une musique) : odeurs voisines reclassées par la règle "
                    "inverse aigu -> frais, grave -> chaud (étape 11)")
p.add_argument("--decoder", action="store_true")
p.add_argument("--modele", default=f"{BASE}/modele_final")
p.add_argument("--vecteurs", default=f"{BASE}/demo/vecteurs_odeurs.npz")
p.add_argument("--sans_hubs", action="store_true", help="voisins musique sans correction des hubs")
p.add_argument("--musiques", default=f"{BASE}/demo/musiques.npz")
args = p.parse_args()

device = str(choisir_gpu())  # la carte qui a le plus de mémoire libre (machine partagée), sinon CPU
mod, cfg = charger_modele(args.modele, "cpu")  # petit modèle : le CPU suffit
V = np.load(args.vecteurs)
M = np.load(args.musiques) if os.path.exists(args.musiques) else None
fam = cfg["familles"]

# ---------- 1. requête -> z brut (si possible), z centré, c
z, entree_dec = None, None  # z brut ; (modalité, vecteur d'entrée) pour --decoder
if args.texte:
    t = traduire(args.texte)
    t = t if t.startswith("sensory:") else "sensory: " + t
    titre = f"texte « {t} »"
    x = bge([t], device)
    z, entree_dec = mod.encoder("texte", x)[0], ("texte", x[0])
    moy = V[f"moy_{args.centre}"]
elif args.smiles:
    titre = f"SMILES {args.smiles}"
    x = torch.from_numpy(morgan(args.smiles))[None]
    z, entree_dec = mod.encoder("mol", x)[0], ("mol", x[0])
    moy = V["moy_molecule"]
elif args.audio:
    titre = f"audio {args.audio}"
    x = clap_depuis_demo()(args.audio, device)[None].cpu()
    z, entree_dec = mod.encoder("audio", x)[0], ("audio", x[0])
    moy = V["moy_audio"]
else:
    titre = f"id {args.id}"
    if args.id in set(V["ids"]):
        j = int(np.where(V["ids"] == args.id)[0][0])
        zc, c = V["z"][j].astype(np.float32), V["c"][j].astype(np.float32)
        q = np.clip(c, 1e-4, 1 - 1e-4)
        logit_c = np.log(q / (1 - q))  # c est stocké après sigmoid
        titre += f" ({V['types'][j]}) : {V['noms'][j][:110]}"
    elif M is not None and args.id in set(M["id"]):
        j = int(np.where(M["id"] == args.id)[0][0])
        zc, c = M["z"][j].astype(np.float32), None  # z centré seulement : pas de c ni de décodage
        titre += f" (musique {M['source'][j]}) : {M['legende'][j][:110]}"
    else:
        sys.exit(f"id inconnu : {args.id}")

with torch.no_grad():
    if z is not None:
        c = torch.sigmoid(mod.c(z[None]))[0].numpy()
        logit_c = mod.c(z[None])[0].numpy()
        zc = F.normalize(z - torch.from_numpy(moy), dim=-1).numpy()

print(f"\n=== {titre}\n")
if c is None:
    print("c : non disponible pour une musique donnée par id (seul son z centré est stocké)")
else:
    cal = f"{args.modele}/calibration_c.npz"
    cote_musique = bool(args.audio)
    if not cote_musique:  # requête odeur : on compare à l'odeur moyenne (c de toutes les odeurs de la démo)
        q = np.clip(V["c"].astype(np.float32), 1e-4, 1 - 1e-4)
        L = np.log(q / (1 - q))
        C = {"moyenne": L.mean(0), "ecart_type": L.std(0) + 1e-6}
    if cote_musique and not os.path.exists(cal):
        C = None
    elif cote_musique:
        C = np.load(cal)
    if C is not None:
        rel = (logit_c - C["moyenne"]) / C["ecart_type"]
        ref = "la musique moyenne" if cote_musique else "l'odeur moyenne"
        print(f"c, familles relatives (écart à {ref}, en écarts-types ; brut entre parenthèses) :")
        for i in np.argsort(-rel[:21])[:6]:
            print(f"  {fam[i]:<10s} {rel[i]:+5.1f}  ({c[i]:.2f})")
    else:
        print("c, familles (brut) :")
        for i in np.argsort(-c[:21])[:6]:
            print(f"  {fam[i]:<10s} {c[i]:.2f}  " + "#" * int(round(20 * c[i])))
    if cfg["n_c"] == 23:
        print(f"  valence {c[21]:.2f}   arousal {c[22]:.2f}   (0 = négatif / calme, 1 = positif / énergique)")

# ---------- 1 bis. requête musique : hauteur -> score frais-chaud prédit (règle inverse, étape 11)
frais_m, h = None, None
if args.audio:
    h = RM.hauteur_fichier(args.audio)
elif c is None:  # musique donnée par id : hauteur précalculée (demo/musiques_desc.npy, NaN = pas calculée)
    fd = args.musiques.replace(".npz", "_desc.npy")
    h = float(np.load(fd)[j, 5]) if os.path.exists(fd) else np.nan
if h is not None:
    if np.isnan(h):
        print("\nhauteur de la musique non disponible : pas de règle frais-chaud")
    else:
        frais_m = float(RM.frais_musique(h))
        print(f"\nhauteur moyenne {h:.1f} MIDI -> score frais-chaud prédit de la musique {frais_m:+.2f} "
              f"(> 0 frais, < 0 chaud ; pente {RM.PENTE}, {RM.MU_H:.1f} ± {RM.SD_H:.1f} MIDI)")
# reclassement : seulement sur demande (--regle_musique) ; pas de gain mesuré sur Mesz (11_musique_vers_odeur.md)
regle = frais_m is not None and args.regle_musique and not args.sans_regle_hauteur
if regle:
    print(f"odeurs voisines reclassées : cos - {RM.BETA} x |frais musique - frais odeur| "
          f"(parmi les {RM.N_RECLASSE} meilleurs cosinus ; --sans_regle_hauteur pour l'ordre brut)")

# ---------- 2. voisins de chaque type
Zo = V["z"].astype(np.float32)
sim_o = Zo @ zc
for typ, nom in TYPES:
    r = np.where(V["types"] == typ)[0]
    o = np.argsort(-sim_o[r])
    if regle:
        sf = RM.scores_frais(RM.logits_c(V["c"][r, :21]), fam)  # score frais de chaque odeur, standardisé par type
        o = RM.reclasser(sim_o[r], frais_m, sf)
    print(f"\n{nom} les plus proches" + (" (règle frais-chaud ; [frais de l'odeur]) :" if regle else " :"))
    for q in o[:args.k]:
        print(f"  {sim_o[r[q]]:+.2f}  " + (f"[{sf[q]:+.1f}]  " if regle else "") + f"{V['ids'][r[q]]}  {V['noms'][r[q]][:110]}")
    if typ == "parfum" and (args.audio or c is None):  # côté musique : familles par vote des parfums voisins
        vote = RM.familles_vote(o, RM.familles_parfumo(V["noms"][r], fam))
        print(f"  familles par vote des {RM.K_VOTE} parfums voisins (part des familles Parfumo, écart à la moyenne "
              "des parfums) : " + ", ".join(f"{fam[i]} {vote[i]:+.2f}" for i in np.argsort(-vote)[:5]))

legendes = []
if M is None:
    print(f"\n(pas de {args.musiques} : pas de voisins musique)")
else:
    Zm = M["z"].astype(np.float32)
    fh = args.musiques.replace(".npz", "_hubs.npy")  # calculé une fois, ~10 s
    if not os.path.exists(fh) or os.path.getmtime(fh) < os.path.getmtime(args.musiques):  # recalculé si l'export change
        np.save(fh, hubs_musiques(Zm, Zo))
    hub = np.zeros(len(Zm), np.float32) if args.sans_hubs else np.load(fh)
    # on écarte les extraits qui ne sont pas de la musique (tutoriels, paroles, bruitages)
    pas_musique = np.array([any(m in str(l).lower() for m in PAS_MUSIQUE) for l in M["legende"]])
    idx, sim_m = voisins(zc, Zm, 20, hub + 10 * pas_musique)
    print("\nmusiques les plus proches (score corrigé des hubs, cosinus affiché) :")
    for j in idx[:args.k]:
        print(f"  {sim_m[j]:+.2f}  {M['id'][j][:60]}\n         {M['legende'][j][:200]}")
    legendes = [M["legende"][j] for j in idx]

# ---------- 3. sortie des décodeurs (option)
if args.decoder:
    if entree_dec is None:
        print("\n--decoder : il faut le z brut (pas un --id)")
    else:
        m0, x0 = entree_dec
        with torch.no_grad():
            rec = {m: mod.decoder(m, z[None])[0] for m in cfg["modalites"]}
        print(f"\ndécodeurs (z -> vecteur d'entrée de chaque modalité) ; reconstruction de l'entrée ({m0}) : ", end="")
        if m0 == "mol":
            b = (torch.sigmoid(rec["mol"]) > 0.5).float()
            print(f"Tanimoto {float((b * x0).sum() / ((b + x0) > 0).sum()):.2f}")
        else:
            print(f"cosinus {float(F.cosine_similarity(rec[m0], x0, dim=0)):.2f}")
        if "mol" in rec:
            b = (torch.sigmoid(rec["mol"]) > 0.5).numpy()
            tani = {n: float((b * f).sum() / max(1, ((b + f) > 0).sum())) for n, f in
                    ((n, morgan(s)) for n, s in MOLS_CONNUES.items())}
            print(f"  Morgan reconstruit : {int(b.sum())} bits allumés ; molécules connues les plus proches (Tanimoto) : "
                  + ", ".join(f"{n} {t:.2f}" for n, t in sorted(tani.items(), key=lambda x: -x[1])[:4]))
        if "texte" in rec:
            r = np.where(np.isin(V["types"], ["matiere", "odeur"]))[0]  # textes courts : on les réencode avec bge
            cache = os.path.expanduser("~/.cache/odeur_demo_bge_noms.npy")
            if os.path.exists(cache):
                E = torch.from_numpy(np.load(cache))
            else:
                E = bge([str(n) for n in V["noms"][r]], device)
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.save(cache, E.numpy())
            s = E @ F.normalize(rec["texte"], dim=0)
            print("  bge reconstruit, fiches matière / odeur les plus proches : "
                  + " | ".join(f"{V['noms'][r[j]][9:60].strip()} ({s[j]:.2f})" for j in torch.argsort(-s)[:4].tolist()))

# ---------- 4. génération MusicGen (option)
if args.generer:
    if args.prompt:
        prompt = args.prompt
    else:
        assert legendes, "il faut demo/musiques.npz (ou --prompt) pour construire le prompt"
        assert c is not None, "--generer depuis un id de musique : donner --prompt"
        prompt = faire_prompt(legendes, c[21], c[22])
        if not args.audio and not args.sans_regle_hauteur:  # règle de hauteur : requêtes odeur seulement
            q = np.clip(V["c"].astype(np.float32), 1e-4, 1 - 1e-4)
            s = score_frais(logit_c, np.log(q / (1 - q)), fam)
            mots = mots_hauteur(s)
            print(f"\nscore frais-chaud {s:+.2f} (> {SEUIL_HAUTEUR} frais, < -{SEUIL_HAUTEUR} chaud) -> « {mots or 'neutre'} »")
            prompt = f"{prompt}, {mots}" if mots else prompt
    print(f"\nprompt MusicGen : {prompt}")
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    dtype = torch.float16 if device == "cuda" else torch.float32  # fp16 : tient dans 4 Go
    proc = AutoProcessor.from_pretrained(MUSICGEN)
    mg = MusicgenForConditionalGeneration.from_pretrained(MUSICGEN, dtype=dtype).to(device).eval()
    entree = proc(text=[prompt], padding=True, return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        audio = mg.generate(**entree, do_sample=True, guidance_scale=3,
                            max_new_tokens=int(args.duree * mg.config.audio_encoder.frame_rate))
    sr = mg.config.audio_encoder.sampling_rate
    audio = audio[0, 0].float().cpu().numpy()
    nom = args.nom or re.sub(r"\W+", "_", (args.texte or args.smiles or args.id or os.path.basename(args.audio)))[:50]
    dossier = f"{os.path.dirname(os.path.abspath(args.vecteurs))}/generations"
    os.makedirs(dossier, exist_ok=True)
    sortie = f"{dossier}/{nom}.wav"
    import scipy.io.wavfile
    scipy.io.wavfile.write(sortie, sr, (np.clip(audio, -1, 1) * 32767).astype(np.int16))
    print(f"généré en {time.time() - t0:.1f} s ({len(audio) / sr:.1f} s d'audio, {device}) -> {os.path.abspath(sortie)}")
