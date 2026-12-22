#!/bin/bash
# Étape 10 sur deepeirb, depuis code/generation/ ; à lancer détaché :
#   setsid nohup bash lance.sh > /dev/null 2>&1 < /dev/null &
# loao.py (test agrégé, sauté s'il est déjà fait) tourne en parallèle de generer.py (reprend : saute les wav
# existants) ; puis analyse.py (env desc).
cd "$(dirname "$0")"
export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
C="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output"
L=../../resultats/generation_hauteur
mkdir -p $L
[ -f $L/loao.json ] || ($C -n odeur python -u loao.py > $L/loao.log 2>&1; echo FINI >> $L/loao.log) &
[ -f $L/generer.log ] && cat $L/generer.log >> $L/generer_passages_precedents.log
[ -f $L/analyse.log ] && cat $L/analyse.log >> $L/analyse_passages_precedents.log
$C -n odeur python -u generer.py > $L/generer.log 2>&1
$C -n desc python -u analyse.py > $L/analyse.log 2>&1
echo FINI >> $L/analyse.log
wait
