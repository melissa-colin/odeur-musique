"""Mesz, Gorla & Zarzo 2023 (« The Music of Perfume ») : 280 improvisations MIDI -> audio piano -> CLAP.

Sur deepeirb, dans code/mesz/ (env odeur, fluidsynth + pretty_midi de conda-forge) :
  python rendu.py stats   -> data/mesz/midi_stats.csv (durée, nombre de notes, hauteur et vélocité moyennes)
  python rendu.py rendre  -> data/mesz/audio/<Pianiste>_<n>.wav (48 kHz, Salamander Grand Piano, crête à -1 dB)
  python rendu.py clap    -> data/mesz/clap.npy + clap_ids.txt (comme l'éval : <= 6 extraits de 10 s, moyenne)
Données à usage académique seulement : ni MIDI ni audio ne quittent deepeirb.
"""
import os
import sys
import math
import subprocess
import numpy as np
import pandas as pd
import pretty_midi
import scipy.io.wavfile

ICI = os.path.dirname(os.path.abspath(__file__))
D = "/data1/mcolin006/odeur-musique/data/mesz"
SF2 = f"{D}/soundfont/SalamanderGrandPiano-SF2-V3+20200602/SalamanderGrandPiano-V3+20200602.sf2"  # CC-BY 3.0
FLUID = "/data1/mcolin006/conda/envs/odeur/bin/fluidsynth"
AROMES = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]  # le 7 est perdu


def fichiers():
    fs = sorted(f for f in os.listdir(f"{D}/midi_brut") if f.endswith(".mid"))
    noms = [f[:-4] for f in fs]
    n = [int(x.rsplit("_", 1)[1]) for x in noms]
    assert set(n) == set(AROMES), f"numéros inattendus : {set(n) ^ set(AROMES)}"
    return noms


def stats():
    lignes = []
    for nom in fichiers():
        pm = pretty_midi.PrettyMIDI(f"{D}/midi_brut/{nom}.mid")
        notes = [n for ins in pm.instruments for n in ins.notes]
        p = np.array([n.pitch for n in notes])
        v = np.array([n.velocity for n in notes])
        pianiste, arome = nom.rsplit("_", 1)
        lignes.append({"id": nom, "pianiste": pianiste, "arome": int(arome), "duree_s": round(pm.get_end_time(), 2),
                       "n_notes": len(notes), "hauteur_moy": round(p.mean(), 2), "hauteur_et": round(p.std(), 2),
                       "velocite_moy": round(v.mean(), 1), "notes_par_s": round(len(notes) / pm.get_end_time(), 2),
                       "programmes": " ".join(sorted({str(i.program) for i in pm.instruments})),
                       "n_pistes": len(pm.instruments)})
    df = pd.DataFrame(lignes)
    df.to_csv(f"{D}/midi_stats.csv", index=False)
    print(df.describe().round(2).to_string())
    print("programmes :", df.programmes.value_counts().to_dict())


def rendre():
    os.makedirs(f"{D}/audio", exist_ok=True)
    tmp = f"{D}/tmp"
    os.makedirs(tmp, exist_ok=True)
    for nom in fichiers():
        sortie = f"{D}/audio/{nom}.wav"
        if os.path.exists(sortie):
            continue
        # tout en piano acoustique (programme 0), pour être sûr que la soundfont a le preset
        pm = pretty_midi.PrettyMIDI(f"{D}/midi_brut/{nom}.mid")
        for ins in pm.instruments:
            ins.program, ins.is_drum = 0, False
        pm.write(f"{tmp}/x.mid")
        subprocess.run([FLUID, "-ni", "-q", "-g", "0.5", "-r", "48000", "-F", f"{tmp}/x.wav", SF2, f"{tmp}/x.mid"],
                       check=True, capture_output=True)
        sr, x = scipy.io.wavfile.read(f"{tmp}/x.wav")
        x = x.astype(np.float32)
        x = x / (np.abs(x).max() + 1e-9) * 10 ** (-1 / 20)  # crête à -1 dB
        scipy.io.wavfile.write(sortie, sr, (x * 32767).astype(np.int16))
        print(nom, sr, f"{len(x) / sr:.1f} s", flush=True)


def clap():
    sys.path.insert(0, f"{ICI}/../features")
    import audio_clap as ac  # mêmes fonctions que l'éval : decode, mel, modèle, embed
    from transformers import ClapFeatureExtractor
    ac.fe = ClapFeatureExtractor.from_pretrained(ac.MODELE)
    model = ac.charge_modele()
    ids, vecs, durees = [], [], []
    for nom in fichiers():
        chemin = f"{D}/audio/{nom}.wav"
        sr, x = scipy.io.wavfile.read(chemin)
        d = len(x) / sr
        n = min(6, max(1, math.ceil(d / ac.DUREE)))  # comme prepare_eval
        res = [ac.mel(x) for x in (ac.decode(chemin, float(t)) for t in np.linspace(0, max(0.0, d - ac.DUREE), n))
               if len(x) >= ac.SR // 2]
        e = ac.embed(model, res).mean(0)
        vecs.append(e / np.linalg.norm(e))
        ids.append(nom)
        durees.append((nom, round(d, 2), len(res)))
    np.save(f"{D}/clap.npy", np.array(vecs, dtype=np.float32))
    open(f"{D}/clap_ids.txt", "w").write("\n".join(ids) + "\n")
    pd.DataFrame(durees, columns=["id", "duree_audio_s", "n_extraits"]).to_csv(f"{D}/clap_extraits.csv", index=False)
    print(len(ids), "improvisations ->", f"{D}/clap.npy")


def verifier():
    """Contrôle : durée audio ≈ durée MIDI (+ queue de résonance), pas de fichier muet, CLAP de norme 1."""
    s = pd.read_csv(f"{D}/midi_stats.csv").merge(pd.read_csv(f"{D}/clap_extraits.csv"), on="id")
    s["ecart_s"] = s.duree_audio_s - s.duree_s
    s["rms_db"] = [round(20 * np.log10(np.sqrt(np.mean((scipy.io.wavfile.read(f"{D}/audio/{i}.wav")[1] / 32768.0) ** 2)) + 1e-9), 1)
                   for i in s.id]
    A = np.load(f"{D}/clap.npy")
    print(s[["duree_s", "duree_audio_s", "ecart_s", "n_extraits", "n_notes", "rms_db"]].describe().round(2).to_string())
    print("normes CLAP :", np.linalg.norm(A, axis=1).min().round(4), np.linalg.norm(A, axis=1).max().round(4))
    print("cosinus CLAP moyen entre improvisations :", round(float((A @ A.T)[np.triu_indices(len(A), 1)].mean()), 3))
    s.to_csv(f"{D}/controle.csv", index=False)


if __name__ == "__main__":
    {"stats": stats, "rendre": rendre, "clap": clap, "verifier": verifier}[sys.argv[1]]()
