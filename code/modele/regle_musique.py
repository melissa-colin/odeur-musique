"""Règle inverse musique -> odeur (étape 11) : aigu -> frais, grave -> chaud.

- hauteur_midi(y) : la même mesure que code/descripteurs/audio_desc.py (pic piptrack le plus fort entre 50 Hz et
  2 kHz, moyenne en MIDI pondérée par magnitude), réécrite en numpy pour tourner dans l'env `odeur` (pas de librosa).
  Vérifiée contre librosa 0.10 (voir code/musique_odeur/evaluer.py verif_hauteur).
- frais_musique(h) = PENTE * (h - MU_H) / SD_H : MU_H, SD_H = moyenne / écart-type de la hauteur des 49 398 musiques
  de la démo (fixés a priori) ; PENTE calée sur les musiques générées hors Mesz de l'étape 10 (evaluer.py calibrer).
- reclasser : score = cos(z) - BETA * |frais_musique - score_frais(odeur)|, sur les N_RECLASSE meilleurs cosinus.
  BETA choisi sur Mesz au niveau arôme (evaluer.py mesz_arome), jamais sur les pubs ni la cohérence.
- familles_vote : moyenne des familles Parfumo des K_VOTE parfums voisins (ceux qui ont des familles), moins la
  moyenne sur tous les parfums.
"""
import re
import math
import subprocess
import numpy as np

SR = 48000
DUREE = 10
MU_H, SD_H = 58.108, 10.191  # hauteur des musiques de la démo (demo/musiques_desc.npy)
PENTE = 0.70  # calée sur les 33 extraits « forte » hors Mesz de l'étape 10 (evaluer.py calibrer)
BETA = 0.5  # choisi sur les 20 arômes Mesz, hauteur standardisée dans la collection (evaluer.py mesz_arome)
N_RECLASSE = 50  # on ne reclasse que les 50 meilleurs cosinus (la règle ne doit pas sortir des voisins)
K_VOTE = 10
FRAIS = ["Fresh", "Citrus", "Green", "Aquatic"]
CHAUD = ["Woody", "Oriental", "Gourmand", "Resinous", "Smoky", "Leathery"]


def decode(chemin, debut, duree=DUREE):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", str(debut), "-t", str(duree), "-i", chemin,
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.float32)


def debuts(chemin):
    """Comme l'éval et clap_audio : jusqu'à 6 extraits de 10 s répartis sur le morceau."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", chemin],
                         capture_output=True, text=True).stdout.strip()
    try:
        d = float(out)
    except ValueError:
        d = DUREE
    return list(np.linspace(0, max(0.0, d - DUREE), min(6, max(1, math.ceil(d / DUREE)))))


def stft_mag(y, n_fft=2048, hop=512):
    """|STFT| comme librosa 0.10 (fenêtre de Hann périodique, centré, bords à zéro)."""
    y = np.pad(y.astype(np.float64), n_fft // 2)
    n = 1 + (len(y) - n_fft) // hop
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    trames = np.stack([y[i * hop:i * hop + n_fft] * w for i in range(n)], 1)
    return np.abs(np.fft.rfft(trames, axis=0))


def hauteur_midi(y, sr=SR, fmin=50, fmax=2000):
    """piptrack de librosa réécrit : pics locaux > 0,1 x max de la trame, interpolation parabolique."""
    S = stft_mag(y)
    n_fft = 2 * (S.shape[0] - 1)
    p2 = S ** 2
    p2[0] *= 0.5
    p2[-1] *= 0.5
    rms = np.sqrt(2 * p2.sum(0) / n_fft ** 2)
    ok = rms > rms.max() * 1e-3
    if ok.sum() < 3:
        return np.nan
    a = S[2:] + S[:-2] - 2 * S[1:-1]
    b = (S[2:] - S[:-2]) / 2
    shift = np.zeros_like(S)
    shift[1:-1] = np.where(np.abs(b) >= np.abs(a), 0, -b / np.where(a == 0, 1, a))
    dskew = 0.5 * np.gradient(S, axis=0) * shift
    f = np.arange(S.shape[0]) * sr / n_fft
    X = S * (S > 0.1 * S.max(0))
    lm = np.zeros_like(S, dtype=bool)
    lm[1:-1] = (X[1:-1] > X[:-2]) & (X[1:-1] >= X[2:])
    lm[-1] = X[-1] > X[-2]
    lm &= ((f >= fmin) & (f < fmax))[:, None]
    pit = np.where(lm, (np.arange(S.shape[0])[:, None] + shift) * sr / n_fft, 0)
    mag = np.where(lm, S + dskew, 0)
    j = mag.argmax(0)
    f0, w = pit[j, np.arange(S.shape[1])], mag[j, np.arange(S.shape[1])]
    g = (f0 > 0) & ok
    if g.sum() == 0:
        return np.nan
    return float(np.average(12 * (np.log2(f0[g]) - np.log2(440.0)) + 69, weights=w[g]))


def hauteur_fichier(chemin):
    h = [hauteur_midi(y) for y in (decode(chemin, d) for d in debuts(chemin)) if len(y) >= SR // 2]
    return float(np.nanmean(h)) if h else np.nan


def frais_musique(h):
    """> 0 : musique aiguë -> odeur fraîche attendue ; < 0 : grave -> chaude."""
    return PENTE * (np.asarray(h, dtype=float) - MU_H) / SD_H


def scores_frais(logits, fam):
    """Score frais-chaud de chaque odeur (comme requete.score_frais), standardisé sur ces odeurs."""
    f, ch = [fam.index(n) for n in FRAIS], [fam.index(n) for n in CHAUD]
    s = logits[..., f].sum(-1) - logits[..., ch].sum(-1)
    return (s - s.mean()) / s.std()


def logits_c(c):
    q = np.clip(np.asarray(c, dtype=np.float32), 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def reclasser(sim, frais_m, frais_o, beta=BETA, n=N_RECLASSE):
    """sim : cosinus musique -> odeurs ; renvoie l'ordre des n meilleurs cosinus après la règle."""
    top = np.argsort(-sim)[:n]
    sc = sim[top] - beta * np.abs(frais_m - frais_o[top])
    return top[np.argsort(-sc)]


def familles_parfumo(noms, fam):
    """Familles Parfumo des parfums, lues dans le nom exporté (« ... [Fresh, Woody] ») ; NaN si aucune."""
    F = np.full((len(noms), len(fam)), np.nan, np.float32)
    for i, n in enumerate(noms):
        m = re.search(r"\[([^\[\]]+)\]\s*$", str(n))
        if m:
            acc = [t.strip() for t in m.group(1).split(",") if t.strip() in fam]
            if acc:
                F[i] = 0
                F[i, [fam.index(t) for t in acc]] = 1 / len(acc)
    return F


def familles_vote(ordre, F, k=K_VOTE):
    """Moyenne des familles des k premiers voisins (dans l'ordre donné) qui ont des familles, moins la moyenne
    générale des parfums."""
    v = [j for j in ordre if not np.isnan(F[j, 0])][:k]
    return F[v].mean(0) - np.nanmean(F, 0)
