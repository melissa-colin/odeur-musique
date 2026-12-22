#!/usr/bin/env bash
# Chaîne d'entraînement (v2, 19/12) : entraîne et évalue le modèle de base et les variantes, puis exporte la démo.
# Une étape à la fois, une seule carte, nice 19. Les résultats v1 (nuit du 18/12) sont dans resultats/modele/v1_nuit/.
# Lancement : cd /data1/mcolin006/odeur-musique/code/modele && setsid nohup bash nuit.sh [variantes...] > /dev/null 2>&1 < /dev/null &
# (sans argument : toutes les variantes de l'étape 3 puis l'export de la démo avec $FINAL, base par défaut ;
#  avec des arguments : seulement ces variantes, sans export. Variantes molécules de l'étape 4 : wd05 drop05 nmol64...)
B=/data1/mcolin006/odeur-musique
R=$B/resultats/modele
C="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
HF="env HF_HOME=$B/hf_cache /data1/mcolin006/conda/bin/conda run -n odeur hf upload Melissa0/odeur-musique-suivi"
LOG=$R/nuit.log
mkdir -p $R
exec >> $LOG 2>&1
cd $B/code/modele
etape() { echo "$(date +%F_%T) >>> $*"; }

etape "cache des données"
$C donnees.py > /dev/null || { etape "ÉCHEC donnees.py"; exit 1; }

# un échec de variante n'arrête pas la suite (sauf base)
for nom in ${@:-base jmc50 lam0 lam01 lam10 sans_va sans_mol}; do
  case $nom in
    base) opt="" ;; jmc50) opt="--part_jmc 0.5" ;;
    lam0) opt="--lam 0" ;; lam01) opt="--lam 0.1" ;; lam10) opt="--lam 10" ;;
    sans_va) opt="--sans_va" ;; sans_mol) opt="--sans_molecules" ;;
    base_g1) opt="--graine 1" ;; wd05) opt="--wd 0.05" ;; drop05|drop05b) opt="--dropout_mol 0.5" ;; drop03) opt="--dropout_mol 0.3" ;; nmol64) opt="--n_mol 64" ;;
    base_p10) opt="--patience 10" ;; base_p10_g1) opt="--patience 10 --graine 1" ;;
    drop05_p10) opt="--dropout_mol 0.5 --patience 10" ;; drop05_p10_g1) opt="--dropout_mol 0.5 --patience 10 --graine 1" ;;
    drop03_p10) opt="--dropout_mol 0.3 --patience 10" ;; drop03_p10_g1) opt="--dropout_mol 0.3 --patience 10 --graine 1" ;;
    *) etape "variante inconnue $nom" ; continue ;;
  esac
  etape "entraînement $nom $opt"
  if $C entrainer.py $opt --sortie $R/$nom && $C evaluer.py --modele $R/$nom > /dev/null; then
    etape "OK $nom"
  else
    etape "ÉCHEC $nom"
    [ $nom = base ] && exit 1
  fi
  # copie de secours des résultats sur le dépôt Hugging Face privé (lisible sans SSH)
  $HF $R/$nom resultats/$nom --repo-type dataset --exclude "*.pt" > /dev/null 2>&1 || etape "upload HF $nom raté"
done

[ -n "$*" ] && { etape "FIN (variantes seules, pas d'export)"; exit 0; }
FINAL=${FINAL:-base}
etape "export de la démo ($FINAL)"
$C exporter_demo.py --modele $R/$FINAL || etape "ÉCHEC exporter_demo.py"
$HF $LOG nuit.log --repo-type dataset > /dev/null 2>&1
etape "FIN DE LA CHAÎNE"
