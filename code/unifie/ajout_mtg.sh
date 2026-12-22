#!/usr/bin/env bash
# Veilleur : attend la fin du téléchargement MTG-Jamendo (mtg_loop.sh) et d'un éventuel build.py en
# cours, décompresse les archives restantes (sans rien supprimer), met à jour data/derived pour
# mtg_jamendo (code/prep), puis ajoute MTG au dataset unifié (incrémental) et revérifie.
# Lancement (détaché) :
#   cd /data1/mcolin006/odeur-musique/code/unifie && setsid nohup ./ajout_mtg.sh > /dev/null 2>&1 < /dev/null &
# Log : unifie/logs/ajout_mtg.log (dernière ligne « MTG AJOUTÉ OK … » ou « ÉCHEC : … »).
B=/data1/mcolin006/odeur-musique
PY=$B/venv/bin/python
export OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 OPENBLAS_NUM_THREADS=14  # ≤ 16 processus/threads
A=$B/data/musique/mtg_jamendo/audio
LOG=$B/unifie/logs/ajout_mtg.log
mkdir -p $B/unifie/logs
exec >> "$LOG" 2>&1
echo "$(date +%F_%T) veilleur démarré (pid $$)"
echec() { echo "$(date +%F_%T) ÉCHEC : $*"; exit 1; }

# 1. attendre la fin de mtg_loop.sh / download.py et d'un build.py unifié en cours
while pgrep -f "mtg_loop.sh|download.py --dataset autotagging_moodtheme" > /dev/null \
      || { [ -f $B/unifie/.cache/build.pid ] && kill -0 "$(cat $B/unifie/.cache/build.pid)" 2> /dev/null; }; do
  sleep 300
done
echo "$(date +%F_%T) téléchargement terminé : $(tail -1 $B/data/logs/mtg_loop.out 2>/dev/null)"

# 2. archives : 100 attendues (autotagging_moodtheme_audio-00..99.tar) ; décompresser celles qui restent
cd $A || echec "dossier $A absent"
n_tar=$(ls | grep -c '^autotagging_moodtheme_audio-[0-9][0-9]\.tar$')
n_dir=$(ls -d [0-9][0-9] 2>/dev/null | wc -l)
echo "$(date +%F_%T) archives .tar présentes : $n_tar ; dossiers décompressés : $n_dir"
for t in autotagging_moodtheme_audio-[0-9][0-9].tar; do
  [ -f "$t" ] || continue
  if ! tar tf "$t" > /dev/null 2>&1; then echo "archive illisible (incomplète ?) : $t"; continue; fi
  echo "$(date +%F_%T) décompression de $t"
  nice -n 19 tar xkf "$t" 2>&1 | grep -v "Cannot open: File exists\|Exiting with failure" | head -5
done
n_mp3=$(find $A -mindepth 2 -name '*.mp3' | wc -l)
n_dir=$(ls -d [0-9][0-9] 2>/dev/null | wc -l)
echo "$(date +%F_%T) après décompression : $n_dir dossiers, $n_mp3 mp3"
[ "$n_mp3" -gt 0 ] || echec "aucun mp3 MTG-Jamendo dans $A ($n_tar archives .tar présentes)"
[ "$n_dir" -lt 100 ] && echo "ATTENTION : seulement $n_dir/100 dossiers d'archives (téléchargement incomplet ?) ; on ajoute ce qui est là"

# 3. data/derived : music.parquet (audio_present, durées) puis embeddings des fiches (cache)
cd $B/code/prep || echec "code/prep absent"
nice -n 19 $PY build_music.py mtg_jamendo || echec "code/prep/build_music.py mtg_jamendo"
nice -n 19 $PY embed.py music || echec "code/prep/embed.py music"

# 4. dataset unifié : MTG seulement (dédoublonnage JMC / Song Describer / sha1 inclus) + vérification
cd $B/code/unifie || echec "code/unifie absent"
echo $$ > $B/unifie/.cache/build.pid
nice -n 19 $PY build.py --sources mtg_jamendo || echec "build.py --sources mtg_jamendo (voir ci-dessus)"
nice -n 19 $PY nettoyage.py || echec "nettoyage.py"
pb=$($PY -c "import json;print(len(json.load(open('$B/unifie/.cache/verif.json'))['problemes']))")
n=$($PY -c "import pandas as pd;i=pd.read_csv('$B/unifie/index.csv',keep_default_na=False);print((i.id.str.startswith('MTG-')).sum(), i.alias.str.contains('MTG-').sum())")
[ "$pb" = "0" ] || echec "MTG ajouté mais la vérification signale $pb problème(s) (unifie/.cache/verif.json, README.md)"
echo "$(date +%F_%T) MTG AJOUTÉ OK (éléments MTG-* et éléments ayant un alias MTG : $n ; $n_mp3 mp3 sur disque)"
