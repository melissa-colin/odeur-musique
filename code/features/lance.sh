#!/bin/bash
# Enchaîne : audio CLAP (reprenable) -> concaténation -> texte bge. Lancement détaché :
#   setsid nohup bash lance.sh > /dev/null 2>&1 < /dev/null &
# Options passées à audio_clap.py train (ex. --jmc 150000) : bash lance.sh --jmc 150000
cd /data1/mcolin006/odeur-musique/code/features
export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
CR="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur"
L=/data1/mcolin006/odeur-musique/features/logs
$CR python audio_clap.py train "$@" >> $L/audio.log 2>&1 &&
$CR python audio_clap.py concat >> $L/audio.log 2>&1
[ -f ../../features/texte_bge.npy ] || $CR python texte_bge.py > $L/texte.log 2>&1
