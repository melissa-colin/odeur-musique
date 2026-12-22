#!/usr/bin/env bash
# Veilleur : attend la fin du re-téléchargement MusicCaps (dl.sh musiccaps) et d'un éventuel build.py
# en cours, puis ajoute MusicCaps au dataset unifié (incrémental), revérifie et refait NETTOYAGE.md.
# Les .wav téléchargés ne sont JAMAIS supprimés ici.
# Lancement (détaché) :
#   cd /data1/mcolin006/odeur-musique/code/unifie && setsid nohup ./ajout_musiccaps.sh > /dev/null 2>&1 < /dev/null &
# Log : unifie/logs/ajout_musiccaps.log (dernière ligne « MUSICCAPS AJOUTÉ OK … » ou « ÉCHEC : … »).
B=/data1/mcolin006/odeur-musique
PY="/data1/mcolin006/conda/bin/conda run -n odeur python"
export OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 OPENBLAS_NUM_THREADS=14
MC=$B/data/musique/musiccaps
LOG=$B/unifie/logs/ajout_musiccaps.log
mkdir -p $B/unifie/logs
exec >> "$LOG" 2>&1
echo "$(date +%F_%T) veilleur démarré (pid $$)"
echec() { rm -f $B/unifie/.cache/build.pid; echo "$(date +%F_%T) ÉCHEC : $*"; exit 1; }

# 1. attendre la fin du téléchargement et de tout build.py du dataset unifié
while pgrep -f "musiccaps_dl.sh" > /dev/null || pgrep -f "python build.py" > /dev/null \
      || { [ -f $B/unifie/.cache/build.pid ] && kill -0 "$(cat $B/unifie/.cache/build.pid)" 2> /dev/null; }; do
  sleep 300
done
n_wav=$(ls $MC/audio | grep -c '\.wav$')
n_manq=$(sort -u $MC/manquants.txt 2>/dev/null | wc -l)
echo "$(date +%F_%T) téléchargement terminé : $n_wav wav, $n_manq vidéos indisponibles (manquants.txt)"
bot=$(grep -ci "confirm you.re not a bot\|sign in to confirm" $B/data/logs/musiccaps.log)
[ "$n_wav" -gt 0 ] || echec "aucun .wav MusicCaps dans $MC/audio"

# 2. dataset unifié : MusicCaps seulement (conversion .opus, dédoublonnage) + vérification + nettoyage
cd $B/code/unifie || echec "code/unifie absent"
echo $$ > $B/unifie/.cache/build.pid
nice -n 19 $PY build.py --sources musiccaps || echec "build.py --sources musiccaps (voir ci-dessus)"
nice -n 19 $PY nettoyage.py || echec "nettoyage.py"
pb=$($PY -c "import json;print(len(json.load(open('$B/unifie/.cache/verif.json'))['problemes']))")
n=$($PY -c "import pandas as pd;i=pd.read_csv('$B/unifie/index.csv',keep_default_na=False,dtype=str);m=i[i.id.str.startswith('MUSICCAPS-')];print(len(m), (m.audio=='True').sum())")
[ "$pb" = "0" ] || echec "MusicCaps ajouté ($n éléments / avec audio) mais la vérification signale $pb problème(s) (unifie/.cache/verif.json)"
[ "$bot" -gt 0 ] && echec "YouTube a demandé une connexion ($bot fois, cookies ~/.secrets/yt_cookies.txt expirés ?) ; $n éléments MUSICCAPS / avec audio intégrés ; renouveler les cookies puis relancer musiccaps_dl.sh et ce veilleur"
rm -f $B/unifie/.cache/build.pid
echo "$(date +%F_%T) MUSICCAPS AJOUTÉ OK (éléments MUSICCAPS-* / avec audio : $n ; $n_wav wav, $n_manq indisponibles ; première construction : 5 252)"
