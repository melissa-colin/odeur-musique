"""Le décodeur « musique » de la v2 : z (512) -> MusicGen gelé, entraîné sur les jetons audio.

MusicGen ne lit pas du texte brut : son décodeur reçoit en `encoder_hidden_states` une suite de L vecteurs de
d_model = 768 (c'est ce que son encodeur T5 produit à partir d'un prompt). La première couche du décodeur musique
met donc z à cette forme, z (512) -> L x 768, parce que les dimensions diffèrent, pas pour imiter T5 : elle
s'apprend avec l'entropie croisée sur les jetons audio EnCodec de la vraie musique, MusicGen restant gelé. Le
gradient remonte jusqu'à z, donc l'entraîneur conjoint de la v2 n'a qu'à importer ce fichier :

    from musique import AdaptateurMusique
    dec = AdaptateurMusique()
    dec.attacher_musicgen(device)             # MusicGen gelé, hors du Module (pas dans state_dict)
    perte = dec.perte_musicgen(z, codes)      # z vient du tronc commun, le gradient y remonte

Modes, depuis code/decodeurs/ (env conda `dev` en local, `odeur` sur deepeirb) :
  python musique.py codes --fichiers a.wav b.mp3    # jetons EnCodec + z de quelques fichiers (essai local)
  python musique.py codes                           # tous les audios de demo/musiques.npz (deepeirb)
  python musique.py cout                            # vérifie le gradient jusqu'à z, mesure temps et mémoire
  python musique.py generer --texte "citron et menthe" --sortie x.wav   # aussi --id, --audio, --z fichier.npy
  python musique.py brut --texte "lemon and mint" --sortie y.wav        # repère externe : le nom à MusicGen
"""
import os
import re
import sys
import time
import math
import argparse
import subprocess
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(os.path.dirname(ICI))
sys.path.insert(0, f"{PROJET}/final/code")      # features.py, modele.py

MUSICGEN = "facebook/musicgen-small"
L_JETONS = 8        # longueur de la suite donnée à MusicGen : petit, c'est une couche, pas un prompt
D_T5 = 768          # d_model de l'encodeur de texte de musicgen-small
SR_MG = 32000       # MusicGen / EnCodec : 32 kHz mono (CLAP, lui, travaille en 48 kHz)
DUREE = 10          # secondes d'audio par musique, comme les extraits CLAP
FINAL = f"{PROJET}/final"
SORTIE = f"{PROJET}/resultats/decodeurs/musique"
RACINE = os.environ.get("ODEUR_RACINE", "/data1/mcolin006/odeur-musique")

# traductions de final/code/demo.py : bge est anglais, --texte accepte quelques mots français
FR_EN = {"rose": "rose", "vanille": "vanilla", "bois": "wood", "boisé": "woody", "fumé": "smoky", "fumée": "smoke",
         "cuir": "leather", "brûlé": "burnt", "agrumes": "citrus", "frais": "fresh", "fraîche": "fresh",
         "menthe": "mint", "doux": "soft sweet", "douce": "soft sweet", "sucré": "sweet", "citron": "lemon",
         "orange": "orange", "jasmin": "jasmine", "musc": "musk", "ambre": "amber", "épicé": "spicy",
         "poivre": "pepper", "cannelle": "cinnamon", "herbe": "grass", "vert": "green", "terre": "earth",
         "mousse": "moss", "mer": "sea", "marin": "marine", "fruité": "fruity", "fleur": "flower",
         "fleurs": "flowers", "floral": "floral", "poudré": "powdery", "encens": "incense", "miel": "honey",
         "café": "coffee", "chocolat": "chocolate", "lavande": "lavender", "pin": "pine", "et": "and",
         "avec": "with", "de": "of", "brûlée": "burnt", "pluie": "rain", "fumées": "smoke", "résine": "resin"}


class AdaptateurMusique(nn.Module):
    """Décodeur musique : z -> L vecteurs de dimension d_model, que MusicGen reçoit en `encoder_hidden_states`.

    C'est la couche d'entrée du décodeur (comme la première couche linéaire des décodeurs CLAP / bge / Morgan),
    pas une projection vers une cible empruntée à T5. MusicGen est gelé ; seule cette couche s'apprend, avec
    `perte_musicgen`.
    """

    def __init__(self, dz=512, L=L_JETONS, d=D_T5, h=1024):
        super().__init__()
        self.L, self.d = L, d
        self.net = nn.Sequential(nn.Linear(dz, h), nn.GELU(), nn.Linear(h, L * d))
        self._mg = []  # liste : MusicGen n'est pas un sous-module, ses poids ne vont ni dans state_dict ni dans l'optimiseur

    def forward(self, z):
        return self.net(z).view(-1, self.L, self.d)

    def attacher_musicgen(self, device="cpu", demi=False):
        self._mg = [charger_musicgen(device, demi)]
        return self._mg[0]

    @property
    def musicgen(self):
        return self._mg[0] if self._mg else None

    @property
    def n_livres(self):
        return self.musicgen.decoder.num_codebooks

    def perte_musicgen(self, z, codes):
        """Entropie croisée des jetons audio (moyenne sur les 4 livres de codes), MusicGen gelé.

        z : (B, 512) ; codes : (B, T, 4) entiers EnCodec. Les entrées du décodeur sont ces mêmes jetons décalés
        d'un pas (jeton de départ en tête) : on prédit donc bien le jeton suivant de chaque livre.
        """
        from transformers.modeling_outputs import BaseModelOutput
        mg = self.musicgen
        h = self(z).to(mg.dtype)
        masque = torch.ones(h.shape[0], h.shape[1], dtype=torch.long, device=h.device)
        cibles = codes.long()
        depart = torch.full(cibles.shape[:1] + (self.n_livres, 1), mg.generation_config.decoder_start_token_id,
                            dtype=torch.long, device=cibles.device)
        entrees = torch.cat([depart, cibles.transpose(1, 2)[..., :-1]], -1)  # (B, livres, T)
        return mg(encoder_outputs=BaseModelOutput(last_hidden_state=h), attention_mask=masque,
                  decoder_input_ids=entrees, labels=cibles).loss


def charger_musicgen(device="cpu", demi=False):
    """MusicGen gelé, en eval. fp16 seulement pour générer (tient dans 4 Go) ; l'entraînement reste en fp32."""
    from transformers import MusicgenForConditionalGeneration
    mg = MusicgenForConditionalGeneration.from_pretrained(
        MUSICGEN, dtype=torch.float16 if demi else torch.float32).to(device).eval()
    mg.requires_grad_(False)
    return mg


def charger_processeur():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(MUSICGEN)


# ---------------------------------------------------------------- jetons EnCodec (mode `codes`)

def decoder_32k(chemin, debut=0.0, duree=DUREE):
    """`duree` secondes à partir de `debut`, mono 32 kHz float32 (comme code/features/audio_clap.py, mais en
    32 kHz : c'est la fréquence de MusicGen, pas les 48 kHz de CLAP)."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", str(debut), "-t", str(duree),
           "-i", chemin, "-ac", "1", "-ar", str(SR_MG), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.float32)


def init_decodeur():
    os.nice(19)


def decoder_tache(t):
    """(id, chemin, debut) -> 10 s d'audio mono 32 kHz, ou None. Tourne dans les processus de décodage."""
    y = decoder_32k(t[1], t[2])
    if len(y) < SR_MG:  # moins d'1 s : on relit depuis le début
        y = decoder_32k(t[1], 0.0)
    return y if len(y) >= SR_MG // 2 else None


def codes_encodec(mg, y):
    """Audio mono 32 kHz -> jetons EnCodec (T, 4), avec l'audio_encoder de MusicGen."""
    x = torch.from_numpy(y.copy())[None, None].to(mg.device, mg.dtype)  # copy : ffmpeg rend un buffer en lecture seule
    with torch.no_grad():
        co = mg.audio_encoder.encode(input_values=x, padding_mask=None).audio_codes
    return co[0, 0].t().cpu().numpy().astype(np.uint16)  # (livres, T) -> (T, livres)


def z_audio(mod, moy_audio, chemin, clap):
    """z centré d'un fichier audio, comme les z de demo/musiques.npz (CLAP -> projecteur -> centrage)."""
    import features
    x = features.clap_fichier(chemin, clap)
    with torch.no_grad():
        z = mod.encoder("audio", torch.from_numpy(x).float()[None])
        return F.normalize(z - torch.from_numpy(moy_audio), dim=-1).numpy()[0]


def taches_deepeirb(n=0):
    """Les musiques de demo/musiques.npz qui ont un audio dans unifie/ : [(id, chemin, debut)]."""
    import pandas as pd
    import features
    voulu = set(np.load(f"{PROJET}/demo/musiques.npz")["id"].tolist())
    idx = pd.read_csv(f"{RACINE}/unifie/index.csv", keep_default_na=False, dtype=str)
    idx = idx[(idx.audio == "True") & idx.id.isin(voulu)]
    t = [(r.id, f"{RACINE}/unifie/audio/{r.id}{r.ext_audio}", features.debut_extrait(r)) for r in idx.itertuples()]
    return t[:n] if n else t


def faire_codes(args):
    """Jetons EnCodec + z de chaque musique -> un .npz aligné par id, que l'entraînement conjoint relira."""
    from modele import charger_modele
    os.makedirs(os.path.dirname(os.path.abspath(args.codes)), exist_ok=True)
    mod, _ = charger_modele(FINAL)  # seulement pour les z qui ne sont pas déjà dans demo/musiques.npz
    V = np.load(f"{FINAL}/demo/vecteurs_odeurs.npz")
    M = np.load(f"{PROJET}/demo/musiques.npz")
    connus = {i: j for j, i in enumerate(M["id"].tolist())}
    Z = M["z"]

    if args.fichiers:
        taches = [(os.path.splitext(os.path.basename(f))[0], f, 0.0) for f in args.fichiers]
    else:
        taches = taches_deepeirb(args.n)
    print(f"{len(taches)} musiques à encoder, device {args.device}")

    clap = None  # chargé seulement s'il manque un z
    ids, codes, zs, t0 = [], [], [], time.time()
    with Pool(args.procs, initializer=init_decodeur) as pool:  # processus créés avant CUDA (comme audio_clap.py)
        mg = charger_musicgen(args.device)
        for k, ((i, chemin, debut), y) in enumerate(zip(taches, pool.imap(decoder_tache, taches, chunksize=4))):
            if y is None:
                print("audio illisible :", i, flush=True)
                continue
            if i not in connus and clap is None:
                import features
                clap = features.charger_clap(args.device)
            ids.append(i)
            codes.append(codes_encodec(mg, y))
            zs.append(Z[connus[i]].astype(np.float32) if i in connus else z_audio(mod, V["moy_audio"], chemin, clap))
            if k % 500 == 0:
                print(f"{k} / {len(taches)}  ({time.time() - t0:.0f} s)", flush=True)

    # toutes les musiques à la même longueur : les plus courtes sont complétées par le jeton de remplissage
    # (2048), que MusicGen remplace lui-même par -100 dans la perte, donc ces pas ne comptent pas
    T = DUREE * mg.config.audio_encoder.frame_rate
    C = np.full((len(codes), T, codes[0].shape[1]), mg.generation_config.pad_token_id, np.uint16)
    for k, c in enumerate(codes):
        C[k, :len(c)] = c[:T]
    np.savez(args.codes, id=np.array(ids), codes=C, z=np.array(zs, np.float16),
             longueur=np.array([min(len(c), T) for c in codes], np.int16))
    print(f"-> {args.codes} : {C.shape} jetons ({C.nbytes / 1e6:.0f} Mo), {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- coût et vérification du gradient

def cout(args):
    """Vérifie que le gradient de la perte de génération arrive jusqu'à z, puis mesure un pas pour plusieurs
    tailles de lot : c'est ce qui dimensionne l'entraînement conjoint. Les codes viennent du .npz s'il existe,
    sinon ils sont tirés au hasard (le coût n'en dépend pas)."""
    device = args.device
    dec = AdaptateurMusique(L=args.L).to(device)
    mg = dec.attacher_musicgen(device)
    T = args.t_max
    if os.path.exists(args.codes):
        C = torch.from_numpy(np.load(args.codes)["codes"][:, :T].astype(np.int64))
        print(f"codes de {args.codes} : {tuple(C.shape)}")
    else:
        C = torch.randint(0, mg.decoder.config.vocab_size, (max(args.lots), T, mg.decoder.num_codebooks))
        print("pas de codes : jetons tirés au hasard (pour la mesure de coût seulement)")

    # 1. le gradient remonte-t-il jusqu'à z ?
    z = torch.randn(1, 512, device=device, requires_grad=True)
    p = dec.perte_musicgen(F.normalize(z, dim=-1), C[:1].to(device))
    p.backward()
    print(f"perte sur 1 exemple {float(p.detach()):.3f} (hasard : ln {mg.decoder.config.vocab_size} = "
          f"{math.log(mg.decoder.config.vocab_size):.3f})")
    print(f"gradient : |dL/dz| max {float(z.grad.abs().max()):.3e}, "
          f"|dL/dW couche 1| max {float(dec.net[0].weight.grad.abs().max()):.3e}, "
          f"paramètres MusicGen avec gradient : {sum(q.grad is not None for q in mg.parameters())}")

    # 2. temps et mémoire d'un pas, par taille de lot
    opt = torch.optim.AdamW(dec.parameters(), 1e-4)
    for lot in args.lots:
        if lot > len(C):
            print(f"lot {lot:3d} : pas assez de codes ({len(C)})")
            continue
        try:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(3):
                t0 = time.time()
                perte = dec.perte_musicgen(F.normalize(torch.randn(lot, 512, device=device), dim=-1),
                                           C[:lot].to(device))
                opt.zero_grad()
                perte.backward()
                opt.step()
                if device == "cuda":
                    torch.cuda.synchronize()
                ts.append(time.time() - t0)
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else float("nan")
            print(f"lot {lot:3d}, T = {T} : {min(ts[1:]):.2f} s/pas, pic mémoire {mem:.2f} Go", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"lot {lot:3d}, T = {T} : mémoire insuffisante")
            torch.cuda.empty_cache()
            break


# ---------------------------------------------------------------- génération (z -> wav)

def jetons(mg, duree):
    return int(duree * mg.config.audio_encoder.frame_rate)


def generer_vecteurs(mg, h, duree=8.0, graine=None, guidage=3):
    """h : (1, L, 768) -> audio. On double le lot avec une branche nulle, ce que MusicGen fait lui-même quand il
    part d'un texte (guidance sans classifieur). Vérifié : avec les vrais vecteurs T5 d'un prompt, cette voie
    rend exactement le même audio que `mg.generate(**processeur(text=...))`."""
    from transformers.modeling_outputs import BaseModelOutput
    h = h.to(mg.device, mg.dtype)
    hh = torch.cat([h, torch.zeros_like(h)], 0)
    masque = torch.zeros(hh.shape[0], hh.shape[1], dtype=torch.long, device=mg.device)
    masque[:h.shape[0]] = 1
    if graine is not None:
        torch.manual_seed(graine)
    with torch.no_grad():
        return mg.generate(input_ids=torch.zeros(h.shape[0], 1, dtype=torch.long, device=mg.device),
                           attention_mask=masque, encoder_outputs=BaseModelOutput(last_hidden_state=hh),
                           do_sample=True, guidance_scale=guidage, max_new_tokens=jetons(mg, duree))


def generer_nom_brut(mg, proc, nom, duree=8.0, graine=None, guidage=3):
    """Repère externe : le nom anglais de l'odeur donné tel quel à MusicGen, sans passer par z."""
    if graine is not None:
        torch.manual_seed(graine)
    with torch.no_grad():
        return mg.generate(**proc(text=[nom], return_tensors="pt").to(mg.device), do_sample=True,
                           guidance_scale=guidage, max_new_tokens=jetons(mg, duree))


def ecrire_wav(mg, audio, chemin):
    import scipy.io.wavfile
    y = audio[0, 0].float().cpu().numpy()
    os.makedirs(os.path.dirname(os.path.abspath(chemin)), exist_ok=True)
    scipy.io.wavfile.write(chemin, mg.config.audio_encoder.sampling_rate, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    return chemin


def charger_adaptateur(chemin, device="cpu"):
    d = torch.load(chemin, map_location="cpu")
    dec = AdaptateurMusique(L=d["L"], d=d["d"])
    dec.load_state_dict(d["etat"])
    return dec.to(device).eval()


def traduire(texte):
    t = "".join(FR_EN.get(m, m) for m in re.findall(r"\w+|\W+", texte.lower()))
    return t if t.startswith("sensory:") else "sensory: " + t


def z_requete(args, device):
    """z (1, 512) d'une requête. --z lit un z déjà calculé ; --texte / --audio / --id passent par le modèle
    actuel, le temps que le tronc commun de la v2 existe."""
    if args.z:
        return np.load(args.z).astype(np.float32).reshape(1, -1)
    from modele import charger_modele
    mod, _ = charger_modele(FINAL)
    V = np.load(f"{FINAL}/demo/vecteurs_odeurs.npz")
    if args.texte:
        import features
        X = torch.from_numpy(features.bge([traduire(args.texte)], device))
        with torch.no_grad():
            z = mod.encoder("texte", X)
            return F.normalize(z - torch.from_numpy(V[f"moy_{args.centre}"]), dim=-1).numpy()
    if args.audio:
        import features
        x = features.clap_fichier(args.audio, features.charger_clap(device))
        with torch.no_grad():
            z = mod.encoder("audio", torch.from_numpy(x).float()[None])
            return F.normalize(z - torch.from_numpy(V["moy_audio"]), dim=-1).numpy()
    if args.id in V["ids"]:
        return V["z"][int(np.where(V["ids"] == args.id)[0][0])].astype(np.float32)[None]
    M = np.load(f"{PROJET}/demo/musiques.npz")
    if args.id in M["id"]:
        return M["z"][int(np.where(M["id"] == args.id)[0][0])].astype(np.float32)[None]
    print(f"id inconnu : {args.id}")
    sys.exit(1)


def generer(args):
    device = args.device
    z = z_requete(args, device)
    dec = charger_adaptateur(args.adaptateur, device)
    mg = charger_musicgen(device, demi=(device == "cuda"))
    t0 = time.time()
    with torch.no_grad():
        audio = generer_vecteurs(mg, dec(torch.from_numpy(z).to(device)), args.duree, args.graine)
    print(f"généré en {time.time() - t0:.1f} s ({device}) -> {ecrire_wav(mg, audio, args.sortie)}")


def brut(args):
    device = args.device
    mg = charger_musicgen(device, demi=(device == "cuda"))
    t0 = time.time()
    audio = generer_nom_brut(mg, charger_processeur(), args.texte, args.duree, args.graine)
    print(f"généré en {time.time() - t0:.1f} s ({device}) -> {ecrire_wav(mg, audio, args.sortie)}")


def principal():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["codes", "cout", "generer", "brut"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--codes", default=f"{SORTIE}/codes.npz")
    p.add_argument("--fichiers", nargs="*", help="codes : encoder ces fichiers au lieu de l'index deepeirb")
    p.add_argument("--n", type=int, default=0, help="codes : nombre de musiques (0 = toutes)")
    p.add_argument("--procs", type=int, default=8, help="codes : processus de décodage ffmpeg")
    p.add_argument("--L", type=int, default=L_JETONS)
    p.add_argument("--t_max", type=int, default=500, help="jetons audio par musique (500 = 10 s)")
    p.add_argument("--lots", type=int, nargs="*", default=[1, 4, 8, 16, 32], help="cout : tailles de lot à mesurer")
    p.add_argument("--adaptateur", default=f"{SORTIE}/adaptateur.pt")
    p.add_argument("--z", help="generer : un z déjà calculé, dans un .npy")
    p.add_argument("--texte")
    p.add_argument("--id")
    p.add_argument("--audio")
    p.add_argument("--centre", default="parfum", choices=["parfum", "matiere", "odeur", "texte_musique"])
    p.add_argument("--sortie", default="extrait.wav")
    p.add_argument("--duree", type=float, default=8.0)
    p.add_argument("--graine", type=int)
    args = p.parse_args()
    if args.device == "auto":
        from modele import choisir_gpu
        args.device = choisir_gpu()
    {"codes": faire_codes, "cout": cout, "generer": generer, "brut": brut}[args.action](args)


if __name__ == "__main__":
    principal()
