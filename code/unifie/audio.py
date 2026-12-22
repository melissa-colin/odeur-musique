"""Matérialisation de l'audio dans unifie/ (relançable, incrémental).

- fichier déjà sur disque (mp3, ogg, flac…) : LIEN PHYSIQUE (os.link) -> aucune place en plus ;
- .wav : converti en Opus 96 kb/s (libopus ; fréquence d'origine si Opus la permet, sinon 48 kHz) ;
- audio dans un parquet (JamendoMaxCaps, EMID) : octets mp3 écrits dans un fichier.
Chaque membre est écrit sous SON id (`audio/<mid>.<ext>`) ; après regroupement des doublons,
build.py retire les fichiers des membres non canoniques (dans unifie/ seulement).

Manifeste (cache) : unifie/.cache/audio/<SRC>.parquet = mid, origine, sig (taille:mtime de la
source), sha1 (des octets d'ORIGINE, wav compris), taille, dst. Un membre déjà présent avec la même
origine et la même signature n'est pas retraité.

« unifie/ fait foi » : si l'origine a été supprimée (NETTOYAGE.md), le membre n'est pas retraité et
garde le sha1 du manifeste ; s'il n'est pas dans le manifeste mais que son fichier existe dans unifie/
(ou dans unifie/.corbeille/), il est « adopté » : sha1 calculé sur le fichier de unifie/, sig = "unifie".
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from commun import CACHE, FFMPEG, N_JOBS, OUT, dans_unifie, restaure, sha1_fichier

MANIF = CACHE / "audio"
COLS = ["mid", "origine", "sig", "sha1", "taille", "dst"]


def _sig(path: str) -> str:
    st = os.stat(path)
    return f"{st.st_size}:{int(st.st_mtime)}"


_DISPO: dict[str, bool] = {}


def origine_dispo(ori: str) -> bool:
    """L'origine brute (fichier, ou parquet pour `<parquet>::<ligne>`) existe encore et n'est pas vide."""
    p = ori.rsplit("::", 1)[0] if "::" in ori else ori
    if p not in _DISPO:
        try:
            _DISPO[p] = os.path.getsize(p) > 0
        except OSError:
            _DISPO[p] = False
    return _DISPO[p]


def _adopte(t):
    mid, ori, dst = t
    try:
        return mid, ori, ("unifie", sha1_fichier(dst), os.path.getsize(dst), dst), None
    except Exception as e:
        return mid, ori, None, repr(e)


def dst_de(m: dict) -> Path:
    base = OUT / ("eval/audio" if m["cote"] == "eval" else "audio")
    return base / f"{m['mid']}{m['ext']}"


def lire_manifeste(src: str) -> pd.DataFrame:
    f = MANIF / f"{src}.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=COLS)


def _ecrit_manifeste(src: str, df: pd.DataFrame):
    MANIF.mkdir(parents=True, exist_ok=True)
    tmp = MANIF / f"{src}.parquet.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, MANIF / f"{src}.parquet")


# ---------------------------------------------------------------------------
# Travailleurs (processus séparés)
# ---------------------------------------------------------------------------
def _fichier(t):
    mid, origine, dst, mode = t
    try:
        sig = _sig(origine)
        h = sha1_fichier(origine)
        dst = Path(dst)
        if mode == "lien":
            if dst.exists() and not os.path.samefile(dst, origine):
                dst.unlink()
            if not dst.exists():
                os.link(origine, dst)
        else:  # opus
            if not dst.exists():
                tmp = dst.with_name(dst.stem + ".tmp.opus")
                sr = _frequence(origine)
                ar = ["-ar", str(sr)] if sr in (8000, 12000, 16000, 24000, 48000) else []
                p = subprocess.run([str(FFMPEG), "-nostdin", "-y", "-v", "error", "-i", origine, "-vn",
                                    "-c:a", "libopus", "-b:a", "96k", *ar, str(tmp)],
                                   capture_output=True, text=True)
                if p.returncode != 0:
                    tmp.unlink(missing_ok=True)
                    return mid, origine, None, f"ffmpeg: {p.stderr.strip()[:300]}"
                os.replace(tmp, dst)
        return mid, origine, (sig, h, dst.stat().st_size, str(dst)), None
    except Exception as e:
        return mid, origine, None, repr(e)


def _frequence(path: str) -> int | None:
    try:
        import mutagen
        f = mutagen.File(path)
        return int(f.info.sample_rate)
    except Exception:
        return None


def _parquet(t):
    """Extrait les lignes demandées d'un parquet : t = (parquet, colonne, [(ligne, mid, dst)])."""
    f, col, items = t
    res = []
    try:
        sig = _sig(f)
        voulu = {r: (mid, dst) for r, mid, dst in items}
        pf = pq.ParquetFile(f)
        i0 = 0
        for batch in pf.iter_batches(batch_size=32, columns=[col]):
            arr = batch.column(0)
            octets = arr.field("bytes").to_pylist()
            for k, b in enumerate(octets):
                r = i0 + k
                if r not in voulu:
                    continue
                mid, dst = voulu[r]
                if not b:
                    res.append((mid, f"{f}::{r}", None, "octets vides"))
                    continue
                dst = Path(dst)
                if not (dst.exists() and dst.stat().st_size == len(b)):
                    tmp = dst.with_name(dst.name + ".tmp")
                    with open(tmp, "wb") as fh:
                        fh.write(b)
                    os.replace(tmp, dst)
                res.append((mid, f"{f}::{r}", (sig, hashlib.sha1(b).hexdigest(), len(b), str(dst)), None))
            i0 += len(octets)
    except Exception as e:
        res.append((None, f, None, repr(e)))
    return res


# ---------------------------------------------------------------------------
def materialise(membres: list[dict], sources: set[str] | None = None, forcer: set[str] = frozenset(),
                n_jobs: int = N_JOBS) -> dict[str, pd.DataFrame]:
    """Traite les membres avec audio des sources demandées (toutes si None) ; renvoie les manifestes
    de TOUTES les sources. `forcer` = mids à retraiter même s'ils sont dans le manifeste."""
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    (OUT / "eval/audio").mkdir(parents=True, exist_ok=True)
    par_src = defaultdict(list)
    for m in membres:
        if m["audio"]:
            par_src[m["src"]].append(m)
    manifs = {}
    for src in sorted(par_src):
        man = lire_manifeste(src)
        # unifie/ fait foi : origine disparue, absent du manifeste, mais fichier présent dans unifie/
        connus = set(man.mid[man.sha1.notna()]) if len(man) else set()
        adopter = [(m["mid"], m["audio"], str(dst_de(m))) for m in par_src[src]
                   if m["mid"] not in connus and not origine_dispo(m["audio"])
                   and dans_unifie(m["cote"], dst_de(m).name) and restaure(dst_de(m))]
        if adopter:
            print(f"[audio] {src}: {len(adopter)} fichiers de unifie/ adoptés (origine supprimée)", flush=True)
            with ProcessPoolExecutor(n_jobs) as ex:
                res = list(ex.map(_adopte, adopter, chunksize=64))
            ok = [(mid, ori, *v) for mid, ori, v, err in res if v]
            if ok:
                df = pd.DataFrame(ok, columns=COLS)
                man = pd.concat([man[~man.mid.isin(set(df.mid))], df], ignore_index=True)
                _ecrit_manifeste(src, man)
        manifs[src] = man
        if sources is not None and src not in sources and not (forcer & {m["mid"] for m in par_src[src]}):
            continue
        connu = {(r.mid, r.origine): r.sig for r in man.itertuples(index=False)}
        fichiers, parquets = [], defaultdict(list)
        for m in par_src[src]:
            if sources is not None and src not in sources and m["mid"] not in forcer:
                continue
            ori = m["audio"]
            if m["mode"] == "parquet":
                pqf, row = ori.rsplit("::", 1)
                try:
                    sig = _sig(pqf)
                except OSError:
                    continue
                if connu.get((m["mid"], ori)) == sig and m["mid"] not in forcer:
                    continue
                parquets[pqf].append((int(row), m["mid"], str(dst_de(m))))
            else:
                try:
                    sig = _sig(ori)
                    if time.time() - os.stat(ori).st_mtime < 120:  # en cours d'écriture (téléchargement)
                        continue
                except OSError:
                    continue
                if connu.get((m["mid"], ori)) == sig and m["mid"] not in forcer:
                    continue
                fichiers.append((m["mid"], ori, str(dst_de(m)), m["mode"]))
        if not fichiers and not parquets:
            continue
        col = "Audio_Filename" if src == "EMID" else "audio"
        taches = [("f", t) for t in fichiers] + [("p", (f, col, it)) for f, it in sorted(parquets.items())]
        print(f"[audio] {src}: {len(fichiers)} fichiers, {sum(len(v) for v in parquets.values())} "
              f"lignes dans {len(parquets)} parquet", flush=True)
        nouveaux, erreurs, t0, fait = [], [], time.time(), 0
        man_ix = man.set_index("mid") if len(man) else None

        def sauve():
            nonlocal man
            if nouveaux:
                df = pd.DataFrame(nouveaux, columns=COLS)
                man = pd.concat([man[~man.mid.isin(set(df.mid))], df], ignore_index=True)
                _ecrit_manifeste(src, man)
                nouveaux.clear()

        with ProcessPoolExecutor(n_jobs) as ex:
            futs = [ex.submit(_fichier if k == "f" else _parquet, t) for k, t in taches]
            for fu in as_completed(futs):
                r = fu.result()
                for mid, ori, ok, err in (r if isinstance(r, list) else [r]):
                    if ok is None:
                        erreurs.append((mid, ori, err))
                    else:
                        nouveaux.append((mid, ori, *ok))
                fait += 1
                if fait % 200 == 0 or len(nouveaux) > 20000:
                    sauve()
                    print(f"[audio] {src}: {fait}/{len(taches)} tâches ({time.time() - t0:.0f} s)", flush=True)
        sauve()
        manifs[src] = man
        if erreurs:
            print(f"[audio] {src}: {len(erreurs)} erreurs, ex. {erreurs[:3]}", flush=True)
            CACHE.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(erreurs, columns=["mid", "origine", "erreur"]).to_csv(
                CACHE / f"erreurs_audio_{src}.csv", index=False)
    return manifs
