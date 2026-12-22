"""Étape 1 : vecteurs gelés. Les trois encodeurs sont pré-entraînés et ne sont jamais réentraînés.

  audio    : CLAP laion/larger_clap_general (larger_clap_music est cassé sur Hugging Face), 512 dimensions
  texte    : BAAI/bge-base-en-v1.5, vecteur CLS normalisé, 768 dimensions
  molécule : empreinte de Morgan (RDKit, rayon 2, 2048 bits)

Sur deepeirb (env conda odeur), depuis final/code/ :
  python features.py texte      -> features/texte_bge.npy        (tous les unifie/texte/<ID>.txt)
  python features.py molecule   -> features/molecule_morgan.npy  (tous les unifie/molecule/<ID>.smi)
  python features.py audio      -> features/audio_clap.npy       (musiques : 1 extrait de 10 s)
  python features.py eval       -> features/eval_audio_clap.npy  (jeux d'éval : moyenne de <= 6 extraits de 10 s)
  python features.py dossier <dossier> <sortie>  -> <sortie>.npy : comme eval, pour tous les fichiers d'un dossier
                                                   (chansons des pubs, improvisations de Mesz rendues en piano)
Chaque <nom>.npy (float16) a son <nom>_ids.txt : un ID par ligne, dans le même ordre.
"""
import os
import sys
import json
import math
import subprocess
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F

RACINE = os.environ.get("ODEUR_RACINE", "/data1/mcolin006/odeur-musique")
U = f"{RACINE}/unifie"
SORTIE = f"{RACINE}/features"
CLAP = "laion/larger_clap_general"
BGE = "BAAI/bge-base-en-v1.5"
SR = 48000
DUREE = 10  # secondes par extrait


def decode(chemin, debut):
    """10 s d'audio à partir de `debut`, mono 48 kHz float32 (ffmpeg par pipe)."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", str(debut), "-t", str(DUREE), "-i", chemin,
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.float32)


def debuts(chemin):
    """Jusqu'à 6 extraits de 10 s répartis sur le morceau."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", chemin],
                         capture_output=True, text=True).stdout.strip()
    d = float(out) if out else DUREE
    return list(np.linspace(0, max(0.0, d - DUREE), min(6, max(1, math.ceil(d / DUREE)))))


FE = None  # extracteur mel de CLAP, chargé une fois par processus


def init_decodeur():
    global FE
    from transformers import ClapFeatureExtractor
    torch.set_num_threads(1)
    FE = ClapFeatureExtractor.from_pretrained(CLAP)


def mels(tache):
    """(chemin, débuts) -> spectrogrammes mel des extraits lisibles."""
    chemin, starts = tache
    res = []
    for d in starts:
        x = decode(chemin, float(d))
        if len(x) < SR and d > 0:  # moins d'1 s : on relit depuis le début
            x = decode(chemin, 0)
        if len(x) >= SR // 2:
            inp = FE(x, sampling_rate=SR, return_tensors="np")
            res.append((inp["input_features"][0], inp["is_longer"][0]))
    return res


def charger_clap(device, half=False):
    from transformers import ClapModel
    model = ClapModel.from_pretrained(CLAP).to(device).eval()
    return model.half() if half else model


@torch.no_grad()
def embed(model, res):
    """Liste de mels -> vecteurs CLAP normalisés (numpy)."""
    dev = model.device
    x = torch.tensor(np.stack([r[0] for r in res]), device=dev, dtype=model.dtype)
    e = model.get_audio_features(input_features=x, is_longer=torch.tensor(np.stack([r[1] for r in res]), device=dev))
    if not torch.is_tensor(e):  # transformers v5
        e = e.pooler_output
    return F.normalize(e.float(), dim=-1).cpu().numpy()


def clap_fichier(chemin, model):
    """Vecteur CLAP d'un fichier audio : moyenne des extraits, normalisée (éval, pubs, Mesz, démo)."""
    if FE is None:
        init_decodeur()
    e = embed(model, mels((chemin, debuts(chemin)))).mean(0)
    return e / np.linalg.norm(e)


def clap_liste(taches, nom):
    """taches = [(id, chemin, débuts)] -> SORTIE/nom.npy. Décodage dans 16 processus, CLAP sur le GPU par lots."""
    ids, vecs, lot = [], [], []

    def vider():
        E = embed(model, [m for _, res in lot for m in res])
        k = 0
        for i, res in lot:
            e = E[k:k + len(res)].mean(0)
            k += len(res)
            ids.append(i)
            vecs.append(e / np.linalg.norm(e))
        lot.clear()

    with Pool(16, initializer=init_decodeur) as pool:  # processus créés avant CUDA
        from modele import choisir_gpu
        model = charger_clap(choisir_gpu(), half=True)  # sur le GPU de deepeirb
        for n, ((i, _, _), res) in enumerate(zip(taches, pool.imap(mels, [t[1:] for t in taches], chunksize=8))):
            if not res:
                print("échec", i, flush=True)
                continue
            lot.append((i, res))
            if sum(len(r) for _, r in lot) >= 64:
                vider()
            if n % 10000 == 0:
                print(n, "/", len(taches), flush=True)
        if lot:
            vider()
    sauver(nom, np.array(vecs), ids)


def sauver(nom, X, ids):
    np.save(f"{nom}.npy", X.astype(np.float16))
    open(f"{nom}_ids.txt", "w").write("\n".join(ids) + "\n")
    print(nom, X.shape)


def bge(textes, device="cpu", half=False, lot=64):
    """bge-base-en-v1.5 : vecteur CLS normalisé (le pooling prévu par le modèle). Textes triés par longueur
    pour limiter le padding, remis dans l'ordre à la fin."""
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(BGE)
    enc = AutoModel.from_pretrained(BGE).to(device).eval()
    if half:
        enc.half()
    ordre = np.argsort([len(t) for t in textes], kind="stable")
    E = np.zeros((len(textes), 768), np.float32)
    for i in range(0, len(textes), lot):
        k = ordre[i:i + lot]
        x = tok([textes[j] for j in k], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            E[k] = F.normalize(enc(**x).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()
    return E


def morgan(smiles):
    """Empreinte de Morgan rayon 2, 2048 bits ; None si le SMILES est invalide."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol).astype(np.uint8)


def debut_extrait(r):
    """Musique d'entraînement : JMC -> début de la tranche de la 1re légende ; sinon le milieu du morceau."""
    if r.id.startswith("JMC-") and r.legendes == "True":
        with open(f"{U}/legendes/{r.id}.jsonl") as f:
            return float(json.loads(f.readline())["debut"])
    try:
        return max(0.0, float(r.duree_s) / 2 - DUREE / 2)
    except ValueError:
        return 0.0


if __name__ == "__main__":
    import pandas as pd
    quoi = sys.argv[1]
    if quoi == "texte":
        idx = pd.read_csv(f"{U}/index.csv", keep_default_na=False, dtype=str)
        ids = list(idx.id[idx.texte == "True"])
        textes = [open(f"{U}/texte/{i}.txt", encoding="utf-8").read().strip() for i in ids]
        from modele import choisir_gpu
        sauver(f"{SORTIE}/texte_bge", bge(textes, choisir_gpu(), half=True, lot=128), ids)
    elif quoi == "molecule":
        ids, fps = [], []
        for f in sorted(os.listdir(f"{U}/molecule")):
            fp = morgan(open(f"{U}/molecule/{f}").read().strip())
            if fp is None:
                print("SMILES invalide :", f)
                continue
            ids.append(f[:-4])
            fps.append(fp)
        np.save(f"{SORTIE}/molecule_morgan.npy", np.array(fps, dtype=np.uint8))  # bits : uint8 plutôt que float16
        open(f"{SORTIE}/molecule_morgan_ids.txt", "w").write("\n".join(ids) + "\n")
    elif quoi == "audio":
        idx = pd.read_csv(f"{U}/index.csv", keep_default_na=False, dtype=str)
        idx = idx[(idx.cote == "musique") & (idx.audio == "True")]
        # JMC (la grosse majorité) lu dans l'ordre des inodes = ordre d'écriture sur le disque dur : bien plus rapide
        jmc = idx[idx.id.str.startswith("JMC-")]
        inode = {e.name: e.inode() for e in os.scandir(f"{U}/audio") if e.name.startswith("JMC-")}
        jmc = jmc.assign(ino=[inode[i + e] for i, e in zip(jmc.id, jmc.ext_audio)]).sort_values("ino")
        lignes = list(idx[~idx.id.str.startswith("JMC-")].sort_values("id").itertuples()) + list(jmc.itertuples())
        clap_liste([(r.id, f"{U}/audio/{r.id}{r.ext_audio}", [debut_extrait(r)]) for r in lignes], f"{SORTIE}/audio_clap")
    elif quoi == "eval":
        ev = pd.read_csv(f"{U}/eval/index.csv", keep_default_na=False, dtype=str)
        chemins = {i: f"{U}/eval/audio/{i}{e}" for i, e in zip(ev.id[ev.audio == "True"], ev.ext_audio[ev.audio == "True"])}
        clap_liste([(i, c, debuts(c)) for i, c in chemins.items()], f"{SORTIE}/eval_audio_clap")
    elif quoi == "dossier":
        d = sys.argv[2]
        clap_liste([(os.path.splitext(f)[0], f"{d}/{f}", debuts(f"{d}/{f}")) for f in sorted(os.listdir(d))], sys.argv[3])
