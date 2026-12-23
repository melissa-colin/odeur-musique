"""Modèle v2 : tout est entraîné, un seul tronc commun, et les décodeurs sont génératifs.

    audio   -> CLAP (affiné)            -> entree["audio"] (512 -> 768)  -\
    texte   -> bge (affiné)             -> entree["texte"] (768 -> 768)  --> TRONC COMMUN -> z (512, normalisé)
    molécule-> réseau de graphe (appris) -> entree["mol"]   (256 -> 768)  -/

    z -> décodeur musique  : AdaptateurMusique -> MusicGen (cross-attention affinée) -> jetons EnCodec
    z -> décodeur texte    : DecodeurTexte     -> distilgpt2 (dernier bloc affiné)   -> jetons de la fiche
    z -> décodeur molécule : DecodeurSmiles    -> GRU appris de zéro                 -> SMILES
    z -> c (21 familles + valence + arousal) -> z'

Les trois décodeurs et leurs pertes viennent de `code/decodeurs/` (les deux autres sessions) : on ne les réécrit
pas, on les importe et on leur donne un z qui n'est plus gelé.
"""
import os
import sys
import json
import math
import subprocess
import torch
import torch.nn as nn
import torch.nn.functional as F

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(os.path.dirname(ICI))
# les dossiers importés sont *ajoutés* à la fin, et code/v2 remis en tête : final/code et code/v2 ont tous les
# deux un modele.py et un donnees.py, et code/decodeurs/commun.py met final/code en tête de sys.path
sys.path.insert(0, ICI)
sys.path.append(f"{PROJET}/final/code")      # features.py : CLAP, bge, décodage audio
sys.path.append(f"{PROJET}/code/decodeurs")  # les trois décodeurs génératifs
import features  # noqa: E402

D_TRONC = 768
DZ = 512
DIM_ENCODEUR = {"audio": 512, "texte": 768, "mol": 256}  # ce que sort chaque encodeur
MODALITES = ["audio", "texte", "mol"]


def choisir_gpu():
    """Reprise de final/code/modele.py. Définie *avant* l'import des décodeurs : code/decodeurs/commun.py fait
    `from modele import charger_modele, choisir_gpu`, et c'est ce fichier-ci qui s'appelle `modele` ici."""
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        try:
            libre = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.split()
            os.environ["CUDA_VISIBLE_DEVICES"] = str(max(range(len(libre)), key=lambda i: int(libre[i])))
        except (FileNotFoundError, ValueError):
            pass
    return "cuda" if torch.cuda.is_available() else "cpu"


def charger_modele(dossier, device="cpu"):
    """Pour code/decodeurs/commun.py, qui attend ce nom. Renvoie le modèle v2 d'un dossier de résultats."""
    return charger_point(f"{dossier}/dernier.pt", device)


from musique import AdaptateurMusique, charger_musicgen  # noqa: E402
from texte import DecodeurTexte                          # noqa: E402
from molecule import DecodeurSmiles                      # noqa: E402
sys.path.insert(0, ICI)  # commun.py vient de remettre final/code en tête


# ---------------------------------------------------------------- encodeur molécule (réseau de graphe)

# traits d'un atome : 10 (numéro atomique) + 6 (degré) + 6 (charge) + 1 (aromatique) + 5 (hydrogènes) + 1 (cycle)
F_ATOME = 29
F_LIAISON = 6  # 4 types de liaison + conjuguée + dans un cycle


class ReseauMolecule(nn.Module):
    """Message passing écrit à la main : chaque atome reçoit la somme des messages de ses voisins, quelques fois
    de suite, puis on résume la molécule par la moyenne et le maximum de ses atomes. RDKit ne sert qu'à lire le
    graphe (voir donnees.py) ; tout ce qui s'apprend est ici."""

    def __init__(self, h=256, couches=3, sortie=DIM_ENCODEUR["mol"]):
        super().__init__()
        self.entree = nn.Linear(F_ATOME, h)
        self.message = nn.ModuleList([nn.Linear(2 * h + F_LIAISON, h) for _ in range(couches)])
        self.maj = nn.ModuleList([nn.Linear(2 * h, h) for _ in range(couches)])
        self.norme = nn.ModuleList([nn.LayerNorm(h) for _ in range(couches)])
        self.tete = nn.Linear(2 * h, sortie)

    def forward(self, atomes, liaisons, aretes, lot, n_molecules):
        """atomes (N, 28) ; liaisons (E, 6) ; aretes (2, E) = (départ, arrivée), les deux sens sont présents ;
        lot (N,) = numéro de molécule de chaque atome."""
        h = F.gelu(self.entree(atomes))
        for msg, maj, nm in zip(self.message, self.maj, self.norme):
            m = F.gelu(msg(torch.cat([h[aretes[0]], h[aretes[1]], liaisons], -1)))
            recu = torch.zeros_like(h, dtype=m.dtype).index_add_(0, aretes[1], m)  # m est en bf16 sous autocast
            h = nm(h + F.gelu(maj(torch.cat([h, recu], -1))))
        n, d = n_molecules, h.shape[1]
        compte = torch.zeros(n, dtype=h.dtype, device=h.device).index_add_(0, lot, torch.ones_like(lot, dtype=h.dtype))
        moy = torch.zeros(n, d, dtype=h.dtype, device=h.device).index_add_(0, lot, h) / compte.clamp(min=1)[:, None]
        maxi = torch.zeros(n, d, dtype=h.dtype, device=h.device).index_reduce_(0, lot, h, "amax", include_self=False)
        return self.tete(torch.cat([moy, maxi], -1))


# ---------------------------------------------------------------- tronc commun

class Bloc(nn.Module):
    """Bloc résiduel du tronc (normalisation d'abord, comme dans les transformeurs récents)."""

    def __init__(self, d=D_TRONC, p=0.1):
        super().__init__()
        self.norme = nn.LayerNorm(d)
        self.net = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))

    def forward(self, h):
        return h + self.net(self.norme(h))


def mlp(d_in, d_out, h=256, p=0.1):
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d_out))


class Modele(nn.Module):
    def __init__(self, vocab_smiles, n_c=23, couches=4, k_prefixe=8, L_musique=8, lm="distilgpt2"):
        super().__init__()
        from transformers import ClapModel, AutoModel
        self.n_c = n_c
        self.clap = ClapModel.from_pretrained(features.CLAP)
        # la tour texte de CLAP ne sert pas : on la gèle pour ne pas lui payer un état d'optimiseur
        self.clap.text_model.requires_grad_(False)
        self.clap.text_projection.requires_grad_(False)
        self.bge = AutoModel.from_pretrained(features.BGE)
        self.gnn = ReseauMolecule()

        self.entree = nn.ModuleDict({m: nn.Linear(DIM_ENCODEUR[m], D_TRONC) for m in MODALITES})
        self.tronc = nn.ModuleList([Bloc() for _ in range(couches)])
        self.norme_tronc = nn.LayerNorm(D_TRONC)
        self.vers_z = nn.Linear(D_TRONC, DZ)

        self.vers_c = mlp(DZ, n_c)
        self.depuis_c = mlp(n_c, DZ)
        self.log_inv_temp = nn.Parameter(torch.tensor(math.log(1 / 0.07)))  # température apprise (comme CLIP)

        self.dec_musique = AdaptateurMusique(DZ, L=L_musique)
        self.dec_texte = DecodeurTexte(lm, k=k_prefixe, dz=DZ)
        self.dec_molecule = DecodeurSmiles(vocab_smiles, dz=DZ)

    # ------------------------------------------------------------ encodeurs -> tronc -> z

    def brut(self, m, e):
        """Sortie de l'encodeur de la modalité m (avant le tronc). `e` = le lot préparé par donnees.py."""
        if m == "audio":
            x = self.clap.get_audio_features(input_features=e["mels"], is_longer=e["longer"])
            if not torch.is_tensor(x):  # transformers v5
                x = x.pooler_output
        elif m == "texte":
            x = self.bge(input_ids=e["ids"], attention_mask=e["masque"]).last_hidden_state[:, 0]
        else:
            x = self.gnn(e["atomes"], e["liaisons"], e["aretes"], e["lot"], e["n"])
        return F.normalize(x.float(), dim=-1)  # même échelle pour les trois encodeurs

    def encoder(self, m, e):
        h = self.entree[m](self.brut(m, e))
        for b in self.tronc:
            h = b(h)
        return F.normalize(self.vers_z(self.norme_tronc(h)), dim=-1)

    def c(self, z):
        return self.vers_c(z)

    def z_prime(self, c_logits):
        return F.normalize(self.depuis_c(torch.sigmoid(c_logits)), dim=-1)

    # ------------------------------------------------------------ affinage léger des deux gros décodeurs

    def affiner_leger(self):
        """MusicGen et le modèle de langage ne sont pas réentraînés en entier : on ne dégèle que les couches par
        lesquelles passe notre conditionnement. Pas de LoRA, donc pas de dépendance en plus (peft), et le même
        effet : le décodeur accepte z sans oublier son métier.
          - MusicGen : la cross-attention du décodeur (c'est elle qui lit `encoder_hidden_states`, donc z).
          - distilgpt2 : il n'a pas de cross-attention (le préfixe entre par les embeddings) ; on dégèle son
            dernier bloc et la normalisation finale, les couches du bas gardant la langue."""
        mg = self.dec_musique.musicgen
        if mg is not None:
            mg.requires_grad_(False)
            for n, p in mg.named_parameters():
                if "encoder_attn" in n or "enc_to_dec_proj" in n:
                    p.requires_grad_(True)
        lm = self.dec_texte.lm
        lm.requires_grad_(False)
        dernier = f"transformer.h.{len(lm.transformer.h) - 1}."
        for n, p in lm.named_parameters():
            if n.startswith(dernier) or n.startswith("transformer.ln_f"):
                p.requires_grad_(True)

    def parametres(self):
        """Tous les paramètres à optimiser, MusicGen compris (il est rangé hors du Module par AdaptateurMusique)."""
        ps = [p for p in self.parameters() if p.requires_grad]
        mg = self.dec_musique.musicgen
        if mg is not None:
            ps += [p for p in mg.parameters() if p.requires_grad]
        return ps

    def etat(self):
        """Seulement ce qui s'entraîne : un point de sauvegarde complet ferait plusieurs Go de poids gelés."""
        d = {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}
        mg = self.dec_musique.musicgen
        if mg is not None:
            d |= {f"musicgen.{n}": p.detach().cpu() for n, p in mg.named_parameters() if p.requires_grad}
        return d

    def charger_etat(self, d):
        self.load_state_dict({k: v for k, v in d.items() if not k.startswith("musicgen.")}, strict=False)
        mg = self.dec_musique.musicgen
        if mg is not None:
            mg.load_state_dict({k[9:]: v for k, v in d.items() if k.startswith("musicgen.")}, strict=False)


# ---------------------------------------------------------------- jetons audio

def codes_encodec(mg, y):
    """Lot d'audio mono 32 kHz (B, T) -> jetons EnCodec (B, t, 4). Pas de gradient : c'est la cible."""
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        co = mg.audio_encoder.encode(input_values=y[:, None].float(), padding_mask=None).audio_codes
    return co[0].transpose(1, 2).long()  # (1, B, livres, t) -> (B, t, livres)


# ---------------------------------------------------------------- sauvegarde / reprise

def construire(cfg, device="cpu", device_musicgen=None):
    """Modèle + MusicGen attaché. MusicGen peut aller sur une autre carte (deepeirb en a deux) : c'est lui qui
    prend le plus de mémoire, et le gradient traverse les cartes tout seul."""
    # cumul en float64 : en float32 le processeur se trompe de 2e-3 sur les grandes matrices d'embeddings
    # (39 M d'éléments), ce qui suffisait à faire crier le garde-fou ci-dessous à tort
    norme = lambda p: float(p.detach().pow(2).sum(dtype=torch.float64)) ** 0.5
    mod = Modele(cfg["vocab_smiles"], cfg["n_c"], cfg["couches"], cfg["k_prefixe"], cfg["L_musique"], cfg["lm"])
    normes = {n: norme(p) for n, p in mod.named_parameters()}
    mod = mod.to(device)
    dmg = device_musicgen or device
    # le décodeur musique suit MusicGen, mais on l'y déplace **par le processeur** : une copie directe d'une
    # carte à l'autre arrive à zéro sur deepeirb, et deux matrices nulles ne peuvent plus jamais apprendre
    # (GELU(0) = 0, donc le gradient des deux couches est nul et l'adaptateur reste mort pour toujours)
    mod.dec_musique.cpu().to(dmg)
    mod.dec_musique.attacher_musicgen(dmg)
    mod.affiner_leger()
    # garde-fou : des poids silencieusement mis à zéro par un déplacement ne se voient nulle part ailleurs
    casses = [n for n, p in mod.named_parameters()
              if abs(norme(p) - normes[n]) > 1e-3 * (normes[n] + 1)]
    if casses:
        print(f"{len(casses)} poids abîmés par le placement sur les cartes, ex. {casses[:5]} : "
              f"les copies directes entre cartes sont cassées sur cette machine.", flush=True)
        exit(3)
    return mod


def charger_point(chemin, device="cpu", device_musicgen=None):
    """(modèle, point) depuis un .pt écrit par entrainer.py. Lisible pendant que l'entraînement continue :
    les points sont écrits dans un fichier temporaire puis renommés."""
    pt = torch.load(chemin, map_location="cpu", weights_only=False)
    mod = construire(pt["cfg"], device, device_musicgen)
    mod.charger_etat(pt["etat"])
    return mod.eval(), pt


def sauver_point(chemin, pt):
    tmp = chemin + ".tmp"
    torch.save(pt, tmp)
    os.replace(tmp, chemin)  # renommage atomique : evaluer.py ne lit jamais un fichier à moitié écrit


def vers(t, dev):
    """Déplace un tenseur d'une carte à l'autre **en repassant par le processeur**.

    Sur deepeirb, les copies directes entre cartes (P2P par le bus PCIe) arrivent à zéro : un scalaire 3.0 envoyé
    de cuda:1 vers cuda:0 arrive à 0.0, alors que `can_device_access_peer` répond True et que PyTorch s'en sert.
    C'est la machine (IOMMU ou ACS), pas le code. Les copies passant par le processeur, elles, sont justes.
    Ici seuls des tenseurs minuscules traversent la frontière (les z et des pertes scalaires), donc le détour ne
    coûte rien. La rétropropagation repasse par le même chemin, donc les gradients sont justes aussi."""
    b = torch.device(dev)
    if b.type == "cuda" and b.index is None:
        b = torch.device("cuda", torch.cuda.current_device())
    if t.device == b:
        return t
    return t.cpu().to(b) if t.device.type == "cuda" and b.type == "cuda" else t.to(b)


def ecreter(params, maxi=1.0):
    """Écrêtage du gradient, à la place de `torch.nn.utils.clip_grad_norm_`, qui est **faux** quand les
    gradients sont répartis sur deux cartes : il empile les normes partielles en les copiant d'une carte à
    l'autre, donc il ignore tout ce qui est sur la seconde (mesuré : 10,49 au lieu de 7,07, et les nan de la
    carte 1 invisibles). On somme les carrés en flottants Python, ce qui ne dépend d'aucune copie entre cartes,
    puis on met les gradients à l'échelle sur place. Rend la norme avant écrêtage."""
    carre = sum(float(p.grad.detach().float().pow(2).sum()) for p in params if p.grad is not None)
    norme = carre ** 0.5
    if norme == norme and norme != float("inf") and norme > maxi:  # ni nan ni inf : l'appelant saute le pas
        for p in params:
            if p.grad is not None:
                p.grad.mul_(maxi / (norme + 1e-6))
    return norme


def infonce(z1, z2, log_inv_temp):
    """InfoNCE symétrique : chaque élément doit retrouver sa paire parmi le lot."""
    # on borne le paramètre avant l'exponentielle, pas après : `exp().clamp(max=100)` a une valeur finie mais
    # une dérivée `0 * inf` = nan dès que l'exponentielle déborde (vérifié : nan à partir de log_inv_temp ~ 90)
    logits = z1 @ z2.T * log_inv_temp.clamp(max=math.log(100)).exp()
    y = torch.arange(len(z1), device=z1.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
