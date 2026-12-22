#!/bin/bash
# Les deux décodeurs génératifs de la v2 (z -> fiche texte, z -> SMILES) sur toutes les données de deepeirb.
# À lancer depuis code/decodeurs/ :   bash texte_molecule_deepeirb.sh
# Les deux entraînements tournent en même temps, un par carte (autorisé pendant les vacances), en nice -n 19.
#
# L'entraînement de la v2 (tronc commun + décodeurs, rien de gelé) est écrit ailleurs. Ce script-ci fait tourner
# les décodeurs seuls : il sert à vérifier la chaîne complète (données, générateur, mesures) sur les vraies
# données, et surtout à mesurer le coût d'un pas (étape 3), qui dimensionne l'entraînement conjoint.
set -u
cd "$(dirname "$0")"

export ODEUR_RACINE=/data1/mcolin006/odeur-musique
export HF_HOME=$ODEUR_RACINE/hf_cache
PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
SORTIE=$ODEUR_RACINE/resultats/decodeurs
ENVOI=$ODEUR_RACINE/envoi_decodeurs/texte_molecule
mkdir -p "$SORTIE" "$ENVOI"

# 1. entraînements, en parallèle sur les deux cartes
CUDA_VISIBLE_DEVICES=0 $PY texte.py entrainer --epoques 3 --lot 64 > "$SORTIE/texte_entrainement.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY molecule.py entrainer --epoques 200 --lot 256 > "$SORTIE/molecule_entrainement.log" 2>&1 &
wait
tail -n 5 "$SORTIE/texte_entrainement.log" "$SORTIE/molecule_entrainement.log"

# 2. évaluations : recouvrement des mots et similarité bge pour le texte ; validité, déjà-vus et Tanimoto (RDKit)
#    pour les molécules. Chacune écrit son CSV d'exemples dans $SORTIE.
CUDA_VISIBLE_DEVICES=0 $PY texte.py evaluer --nb 1000 > "$SORTIE/texte_evaluation.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY molecule.py evaluer > "$SORTIE/molecule_evaluation.log" 2>&1 &
wait
cat "$SORTIE/texte_evaluation.log" "$SORTIE/molecule_evaluation.log"

# 3. coût d'un pas (pour dimensionner l'entraînement conjoint avec les projecteurs)
{ $PY texte.py cout --lot 256; $PY molecule.py cout --lot 256; } > "$SORTIE/cout_un_pas.log" 2>&1
cat "$SORTIE/cout_un_pas.log"

# 4. quelques exemples lisibles pour le rapport
: > "$SORTIE/exemples_requetes.txt"
for T in "vanille sucrée" "agrumes frais, menthe" "bois fumé, cuir" "rose poudrée, musc"; do
  $PY texte.py generer --texte "$T" >> "$SORTIE/exemples_requetes.txt" 2>&1
  $PY molecule.py generer --texte "$T" --n_smiles 5 >> "$SORTIE/exemples_requetes.txt" 2>&1
done

# 5. résultats agrégés à rapatrier (pas les .pt, qui restent sur deepeirb)
cp "$SORTIE"/*.csv "$SORTIE"/*.json "$SORTIE"/*.log "$SORTIE/exemples_requetes.txt" "$ENVOI/"
echo "-> $ENVOI"
ls -l "$ENVOI"
