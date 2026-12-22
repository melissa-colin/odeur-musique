#!/bin/bash
# Exemples musique -> odeurs, avant (ordre brut) / après (--regle_musique). Depuis code/musique_odeur/ :
#   PC       : HF_HUB_OFFLINE=1 PY="conda run --no-capture-output -n dev python -u" bash exemples.sh
#   deepeirb : HF_HOME=/data1/mcolin006/odeur-musique/hf_cache \
#              PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u" bash exemples.sh
cd "$(dirname "$0")/../modele"
PY=${PY:-"conda run --no-capture-output -n odeur python -u"}
D=../../demo; [ -d "$D" ] || D=../../resultats/demo
SORTIE=../../resultats/musique_vers_odeur/exemples
mkdir -p "$SORTIE"
ex() {  # ex <nom> <arguments de requete.py>
    nom=$1; shift
    $PY requete.py "$@" -k 5 > "$SORTIE/${nom}_avant.txt" 2>/dev/null
    $PY requete.py "$@" -k 5 --regle_musique > "$SORTIE/${nom}_apres.txt" 2>/dev/null
    echo "$nom : $(grep -c . "$SORTIE/${nom}_apres.txt") lignes"
}
ex deam10        --audio $D/exemples/DEAM-10.mp3
ex musiccaps     --audio $D/exemples/MUSICCAPS--0Gj8-vB1q4.opus
ex gen_agrumes   --audio $D/generations/agrumes_menthe.wav
ex gen_test_agrumes --audio $D/generations/test_agrumes.wav
ex gen_fumee     --audio $D/generations/fumee_cuir.wav
ex gen_vanilline --audio $D/generations/vanilline.wav
ex grave         --id MUSICCAPS-s59pQGs7Q3E
ex aigue         --id MUSICCAPS-bwHPVG6vbNQ
