#!/bin/bash
# Étape 11 sur deepeirb (pas encore lancé : SSH coupé le 21/12). Depuis code/musique_odeur/ :
#   setsid nohup bash lance.sh > /dev/null 2>&1 < /dev/null &
# ~15 min (le plus long : CLAP des 276 extraits non neutres de l'étape 10). Une carte, nice 19.
cd "$(dirname "$0")"
export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
L=../../resultats/musique_vers_odeur
mkdir -p $L
for q in pubs coherence mesz generees; do
    $PY deepeirb.py $q > $L/deepeirb_$q.log 2>&1
done
# tests de la démo et exemples avec l'env odeur
(cd ../modele && PY="$PY" SORTIES=sorties_tests bash tests_demo.sh > $L/tests_demo.log 2>&1)
PY="$PY" bash exemples.sh > $L/exemples_deepeirb.log 2>&1
echo fini > $L/deepeirb_fini.txt
