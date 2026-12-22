#!/usr/bin/env bash
# Étape 6 : réglage fin de drop03_p10 avec les pseudo-paires musique -> odeur, plusieurs lambda_po.
# Lancement : cd code/modele && setsid nohup bash po.sh [variantes...] > /dev/null 2>&1 < /dev/null &
#   variante = nom:lambda_po:graine (défaut : témoin lambda_po = 0, puis 0.1, 0.3, 1)
B=/data1/mcolin006/odeur-musique
R=$B/resultats/modele
C="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
exec >> $R/po.log 2>&1
cd $B/code/modele
VARIANTES=${@:-"po_l0:0:0 po_l01:0.1:0 po_l03:0.3:0 po_l1:1:0"}
for v in $VARIANTES; do
  IFS=: read nom lam g <<< "$v"
  echo "$(date +%T) >>> $nom (lam_po $lam, graine $g)"
  $C entrainer.py --dropout_mol 0.3 --depuis $R/drop03_p10/modele.pt --pseudo_paires $B/resultats/pseudo_paires/paires.npz \
     --lam_po $lam --lr 1e-4 --epochs 30 --patience 5 --graine $g --sortie $R/$nom \
  && $C evaluer.py --modele $R/$nom && $C evaluer.py --modele $R/$nom --split val
done
echo "$(date +%T) FIN"
