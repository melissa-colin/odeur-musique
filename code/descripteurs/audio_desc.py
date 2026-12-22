"""Descripteurs audio simples (registre, densité, volume, brillance, hauteur) avec librosa.

Mêmes extraits que CLAP (features/audio_clap.py) : 48 kHz mono décodé par ffmpeg, extraits de 10 s ;
Mesz et pubs : jusqu'à 6 extraits répartis sur le morceau (comme l'éval) ; démo : 1 extrait (comme le train :
milieu du morceau, ou début de la 1re légende pour JMC). On moyenne les extraits.

Sur deepeirb, env conda `desc` (librosa ; l'env `odeur` n'a pas librosa ni numba) :
  nice -n 19 conda run -n desc python audio_desc.py mesz   -> data/mesz/desc.csv
  nice -n 19 conda run -n desc python audio_desc.py pubs   -> data/pubs_parfums/desc.csv
  nice -n 19 conda run -n desc python audio_desc.py demo --minutes 45 -> resultats/demo/musiques_desc.npy (NaN = pas fait)
"""
import os
import sys
import json
import math
import time
import argparse
import subprocess
for v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[v] = "1"  # 1 fil par processus : machine partagée
import numpy as np
import pandas as pd
from multiprocessing import Pool

B = "/data1/mcolin006/odeur-musique"
U = f"{B}/unifie"
SR = 48000
DUREE = 10
NOMS = ["log_centroide", "onsets_par_s", "rms_db", "log_rolloff", "log_largeur", "hauteur_midi"]


def decode(chemin, debut):
    """10 s à partir de `debut`, mono 48 kHz float32 (comme audio_clap.decode)."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", str(debut), "-t", str(DUREE), "-i", chemin,
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.float32)


def duree(chemin):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", chemin],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return DUREE


def desc_extrait(y):
    """6 nombres pour un extrait. Trames silencieuses (RMS < -60 dB sous le max) ignorées pour les moyennes spectrales."""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    rms = librosa.feature.rms(S=S, frame_length=2048)[0]
    ok = rms > rms.max() * 1e-3
    if ok.sum() < 3:
        return None
    cen = librosa.feature.spectral_centroid(S=S, sr=SR)[0][ok]
    rol = librosa.feature.spectral_rolloff(S=S, sr=SR, roll_percent=0.85)[0][ok]
    lar = librosa.feature.spectral_bandwidth(S=S, sr=SR)[0][ok]
    on = librosa.onset.onset_detect(y=y, sr=SR, hop_length=512, units="time")
    # hauteur : à chaque trame, le pic piptrack le plus fort entre 50 Hz et 2 kHz ; moyenne en MIDI pondérée par magnitude
    p, m = librosa.piptrack(S=S, sr=SR, fmin=50, fmax=2000)
    j = m.argmax(0)
    f0, w = p[j, np.arange(p.shape[1])], m[j, np.arange(p.shape[1])]
    g = (f0 > 0) & ok
    h = float(np.average(librosa.hz_to_midi(f0[g]), weights=w[g])) if g.sum() > 0 else np.nan
    return [np.log(cen.mean() + 1), len(on) / (len(y) / SR), 20 * np.log10(rms.mean() + 1e-8),
            np.log(rol.mean() + 1), np.log(lar.mean() + 1), h]


def desc_fichier(arg):
    """arg = (id, chemin, liste des débuts) -> (id, moyenne des extraits ou None)."""
    i, chemin, debuts = arg
    try:
        res = []
        for d in debuts:
            y = decode(chemin, float(d))
            if len(y) >= SR // 2:
                r = desc_extrait(y)
                if r is not None:
                    res.append(r)
        if not res:
            return i, None
        return i, np.nanmean(np.array(res, dtype=np.float64), 0)
    except Exception as e:
        print("erreur", i, e, flush=True)
        return i, None


def debuts_eval(chemin):
    d = duree(chemin)
    n = min(6, max(1, math.ceil(d / DUREE)))  # comme prepare_eval
    return list(np.linspace(0, max(0.0, d - DUREE), n))


def init():
    os.nice(19)


def lancer(taches, nproc=16):
    out = {}
    with Pool(nproc, initializer=init) as pool:
        for i, r in pool.imap_unordered(desc_fichier, taches, chunksize=4):
            out[i] = r
    return out


def tableau(out, ids, chemin_csv):
    df = pd.DataFrame([out[i] if out.get(i) is not None else [np.nan] * len(NOMS) for i in ids], columns=NOMS)
    df.insert(0, "id", ids)
    df.to_csv(chemin_csv, index=False)
    print(df.describe().round(3).to_string())
    print(df.isna().sum().to_string())


def mesz():
    D = f"{B}/data/mesz"
    ids = open(f"{D}/clap_ids.txt").read().split()
    taches = [(i, f"{D}/audio/{i}.wav", debuts_eval(f"{D}/audio/{i}.wav")) for i in ids]
    tableau(lancer(taches), ids, f"{D}/desc.csv")


def pubs():
    D = f"{B}/data/pubs_parfums"
    ids = open(f"{D}/clap_ids.txt").read().split()
    taches = [(i, f"{D}/audio/{i}.wav", debuts_eval(f"{D}/audio/{i}.wav")) for i in ids]
    tableau(lancer(taches), ids, f"{D}/desc.csv")


def debut_train(r):
    """Comme audio_clap.debut_extrait : JMC -> début de la 1re légende ; sinon milieu ; durée inconnue : 0."""
    if r["id"].startswith("JMC-") and r["legendes"] == "True":
        with open(f"{U}/legendes/{r['id']}.jsonl") as f:
            return float(json.loads(f.readline())["debut"])
    try:
        d = float(r["duree_s"])
    except ValueError:
        return 0.0
    return max(0.0, d / 2 - DUREE / 2)


def demo(minutes):
    """49 409 musiques de la démo, ordre aléatoire fixe, sauvegarde régulière ; arrêt après `minutes`."""
    sortie = f"{B}/resultats/demo/musiques_desc.npy"
    ids = np.load(f"{B}/resultats/demo/musiques.npz", allow_pickle=True)["id"]
    ix = pd.read_csv(f"{U}/index.csv", keep_default_na=False, dtype=str,
                     usecols=["id", "ext_audio", "duree_s", "legendes"]).set_index("id")
    X = np.load(sortie) if os.path.exists(sortie) else np.full((len(ids), len(NOMS)), np.nan, np.float32)
    pos = {i: k for k, i in enumerate(ids)}
    ordre = np.random.default_rng(0).permutation(len(ids))
    t0 = time.time()
    taches = []
    for k in ordre:
        if not np.isnan(X[k]).all():
            continue
        r = ix.loc[ids[k]]
        taches.append((ids[k], f"{U}/audio/{ids[k]}{r['ext_audio']}", [debut_train({"id": ids[k], **r})]))
    print(len(taches), "à faire", flush=True)
    fait = 0
    with Pool(16, initializer=init) as pool:
        for i, r in pool.imap_unordered(desc_fichier, taches, chunksize=8):
            if r is not None:
                X[pos[i]] = r
            fait += 1
            if fait % 2000 == 0:
                np.save(sortie, X)
                print(f"{fait} en {time.time() - t0:.0f} s", flush=True)
            if time.time() - t0 > minutes * 60:
                print("limite de temps atteinte", flush=True)
                pool.terminate()
                break
    np.save(sortie, X)
    print(f"fini : {int((~np.isnan(X).all(1)).sum())} / {len(ids)} musiques avec descripteurs, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("quoi", choices=["mesz", "pubs", "demo", "essai"])
    ap.add_argument("--minutes", type=float, default=45)
    a = ap.parse_args()
    if a.quoi == "essai":  # temps sur 3 improvisations
        t0 = time.time()
        for i in ["AMarino_1", "AMarino_10", "AMarino_11"]:
            c = f"{B}/data/mesz/audio/{i}.wav"
            print(desc_fichier((i, c, debuts_eval(c))))
        print(f"{time.time() - t0:.1f} s")
    else:
        {"mesz": mesz, "pubs": pubs}.get(a.quoi, lambda: demo(a.minutes))()
