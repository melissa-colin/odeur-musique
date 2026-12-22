#!/usr/bin/env bash
# drop03_p10 s'arrêtait à la dernière époque autorisée (60) : on entraîne plus longtemps, 2 graines.
# Lancement : cd code/modele && setsid nohup bash long.sh > /dev/null 2>&1 < /dev/null &
B=/data1/mcolin006/odeur-musique
R=$B/resultats/modele
C="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
exec >> $R/long.log 2>&1
cd $B/code/modele
for g in 0 1; do
  nom=drop03_long_g$g
  echo "$(date +%T) >>> $nom"
  $C entrainer.py --dropout_mol 0.3 --patience 15 --epochs 200 --graine $g --sortie $R/$nom && $C evaluer.py --modele $R/$nom
done
echo "$(date +%T) FIN"
