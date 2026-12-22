#!/usr/bin/env bash
# Réglage fin de drop03_p10 avec les paires de Mesz (audio d'improvisation <-> texte (a) de l'arôme), en validation
# croisée : un pianiste tenu à part (14 plis) puis un arôme tenu à part (20 plis). Le modèle final n'est pas remplacé.
# Lancement : cd code/mesz && setsid nohup bash cv.sh > /dev/null 2>&1 < /dev/null &
B=/data1/mcolin006/odeur-musique
R=$B/resultats/modele/mesz
P=$B/data/mesz/plis
C="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
export HF_HOME=$B/hf_cache
mkdir -p $R
exec >> $R/cv.log 2>&1
regler() {  # $1 = sortie, $2 = pli (vide = témoin sans vraies paires)
  [ -f $1/modele.pt ] && return
  $C $B/code/modele/entrainer.py --dropout_mol 0.3 --depuis $B/resultats/modele/drop03_p10/modele.pt --lr 1e-4 \
     --epochs 5 --patience 5 --sortie $1 ${2:+--paires_reelles $P/$2.npz --lam_reel 1}
}
cd $B/code/modele
echo "$(date +%T) >>> témoin"
regler $R/temoin ""
for k in $(seq 0 13); do echo "$(date +%T) >>> pianiste $k"; regler $R/pianiste_$k pianiste_$k; done
$C $B/code/mesz/tester.py cv --quoi pianiste --motif "$R/pianiste_{k}" --temoin $R/temoin
for k in $(seq 0 19); do echo "$(date +%T) >>> arôme $k"; regler $R/arome_$k arome_$k; done
$C $B/code/mesz/tester.py cv --quoi arome --motif "$R/arome_{k}" --temoin $R/temoin
$C evaluer.py --modele $R/pianiste_0  # régressions (audio->texte, molécule->texte, V/A) sur un pli
$C evaluer.py --modele $R/arome_0
$C evaluer.py --modele $R/temoin
echo "$(date +%T) FIN"
