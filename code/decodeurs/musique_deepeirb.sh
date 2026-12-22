#!/bin/bash
# Décodeur musique de la v2, sur deepeirb : jetons EnCodec de toutes les musiques, puis coût d'un pas sur la carte.
# L'entraînement lui-même est celui de la v2 (tronc commun + décodeurs), écrit ailleurs : ce script ne fait que
# préparer ses données et mesurer ce qu'un pas coûte, pour choisir la taille de lot.
#
# À lancer depuis code/decodeurs/ (code et demo/ copiés dans /data1/mcolin006/odeur-musique/projet/) :
#   setsid nohup bash musique_deepeirb.sh > /dev/null 2>&1 < /dev/null &
# Les deux cartes sont utilisables (vacances), nice -n 19. Reprend là où il s'est arrêté : l'étape 1 est sautée
# si codes.npz existe déjà.
set -u
export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
export ODEUR_RACINE=/data1/mcolin006/odeur-musique
PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"

ICI=$(cd "$(dirname "$0")" && pwd)
RES=$(cd "$ICI/../.." && pwd)/resultats/decodeurs/musique
ENVOI=/data1/mcolin006/odeur-musique/envoi_decodeurs/musique
mkdir -p "$RES" "$ENVOI"

# 1. jetons EnCodec des 49 409 musiques de demo/musiques.npz (10 s, 32 kHz mono) -> environ 200 Mo
if [ ! -f "$RES/codes.npz" ]; then
  $PY musique.py codes --procs 8 > "$RES/codes.log" 2>&1
fi

# 2. coût d'un pas sur la carte (temps et pic mémoire par taille de lot) + vérification du gradient jusqu'à z,
#    sur 10 s (T = 500) puis sur 5 s (T = 250), pour dimensionner l'entraînement conjoint
$PY musique.py cout --t_max 500 --lots 1 4 8 16 32 64 > "$RES/cout_500.log" 2>&1
$PY musique.py cout --t_max 250 --lots 8 16 32 64 128 > "$RES/cout_250.log" 2>&1

# 3. repère externe : les 10 noms anglais du test d'écoute donnés tels quels à MusicGen (8 s, graines du CSV)
if [ ! -f "$RES/brut.log" ]; then
  : > "$RES/brut.log"
  # colonnes 3 et 6 de extraits.csv : requete (nom anglais) et graine, une fois par odeur
  awk -F, 'NR > 1 && !vu[$3]++ {print $3 "\t" $6}' "$ICI/../../evaluation_humaine/extraits.csv" > "$RES/brut.liste"
  while IFS=$'\t' read -r nom graine; do
    $PY musique.py brut --texte "$nom" --graine "$graine" --duree 8 \
        --sortie "$RES/wav_brut/$(echo "$nom" | tr -c '[:alnum:]' '_').wav" >> "$RES/brut.log" 2>&1
  done < "$RES/brut.liste"
fi

# 4. résultats agrégés seulement (ni wav, ni .pt, ni codes.npz)
cp -f "$RES"/*.log "$ENVOI"/ 2>/dev/null
ls -l "$ENVOI"
