#!/usr/bin/env bash
# Réglage fin de drop03_p10 avec les vraies paires des pubs, en validation croisée (5 plis par marque).
# Lancement : cd code/pubs && setsid nohup bash cv.sh [lambdas...] > /dev/null 2>&1 < /dev/null &
B=/data1/mcolin006/odeur-musique
R=$B/resultats/modele/pubs
P=$B/data/pubs_parfums/plis
C="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
mkdir -p $R
exec >> $R/cv.log 2>&1
LAMBDAS=${@:-"1 5"}
regler() {  # $1 = sortie, $2 = lambda, $3 = pli (vide = témoin sans vraies paires)
  [ -f $1/modele.pt ] && return
  $C $B/code/modele/entrainer.py --dropout_mol 0.3 --depuis $B/resultats/modele/drop03_p10/modele.pt --lr 1e-4 \
     --epochs 5 --patience 5 --sortie $1 ${3:+--paires_reelles $P/pli_$3.npz --lam_reel $2}
}
cd $B/code/modele
echo "$(date +%T) >>> témoin (même réglage, sans vraies paires)"
regler $R/temoin 0 ""
for lam in $LAMBDAS; do
  for k in 0 1 2 3 4; do
    echo "$(date +%T) >>> lam_reel $lam, pli $k"
    regler $R/l${lam}_pli$k $lam $k
  done
  $C $B/code/pubs/tester.py cv --modele "$R/l${lam}_pli{k}" --temoin $R/temoin
  $C evaluer.py --modele $R/l${lam}_pli0  # régressions (audio->texte, molécule->texte, V/A) sur un pli
done
$C evaluer.py --modele $R/temoin
echo "$(date +%T) FIN"
