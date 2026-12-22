#!/bin/bash
# Étape 10, tâche 4 sur deepeirb : tests de la démo puis régénération des 4 exemples (anciens -> generations/avant_10/).
#   setsid nohup bash demo.sh > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")/../modele"
export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
export PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
G=../../resultats/demo/generations
L=../../resultats/generation_hauteur
mkdir -p $G/avant_10
cp -p $G/*.wav $G/avant_10/
bash tests_demo.sh > $L/tests_demo.log 2>&1
echo "code retour $?" >> $L/tests_demo.log
cp $L/tests_demo.log ../../resultats/demo/tests.log
for a in "agrumes_menthe|--texte|agrumes frais, menthe" "fumee_cuir|--texte|fumée, cuir, bois brûlé" \
         "rose_vanille|--texte|rose et vanille, doux" "vanilline|--smiles|O=Cc1ccc(O)c(OC)c1"; do
    IFS='|' read -r nom opt val <<< "$a"
    $PY requete.py $opt "$val" --generer --duree 10 --nom "$nom" > $L/demo_$nom.log 2>&1
    echo "$nom : code $?" >> $L/demo.log
done
echo FINI >> $L/demo.log
