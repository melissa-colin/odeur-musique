#!/bin/bash
# Entraînement de la v2 sur deepeirb, avec reprise automatique et suivi sans SSH.
#
#   ./lance.sh                 # entraîne (ou reprend) le modèle « base » et le suit
#   ./lance.sh base 4          # idem, en évaluant le dernier point toutes les 4 heures
#   ./lance.sh base 0          # une seule évaluation du dernier point, sans entraîner
#   ./lance.sh base 4 6        # prolonge jusqu'à 6 époques en reprenant là où on en était
#
# Relancer le script reprend l'entraînement là où il s'était arrêté (entrainer.py lit dernier.pt).
#
# Pour arrêter : tuer d'abord ce script et son sous-shell de relance, seulement ensuite entrainer.py.
# Dans l'autre ordre, le sous-shell voit un code non nul (SIGTERM) et relance l'entraînement deux minutes
# plus tard, en plus de celui qu'on vient de lancer à la main.
# Les deux cartes servent : les encodeurs et le tronc sur la 0, MusicGen sur la 1.
# Les résultats agrégés (pertes, évaluations, exemples, journaux ; jamais les .pt) sont copiés dans envoi_v2/.

cd "$(dirname "$0")" || exit 1
NOM=${1:-base}
HEURES=${2:-4}
EPOQUES=${3:-3}   # entrainer.py reprend au dernier point : relancer avec un nombre plus grand prolonge
                  # l'entraînement sans rien recalculer

RACINE=/data1/mcolin006/odeur-musique
export ODEUR_RACINE=$RACINE
export HF_HOME=$RACINE/hf_cache
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export TOKENIZERS_PARALLELISM=false
# MusicGen remplit presque sa carte (47 Go réservés sur 49) : cet allocateur réduit beaucoup la fragmentation,
# donc le risque de manquer de mémoire sur un lot un peu plus gros que les autres.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
SORTIE=$RACINE/resultats/v2/$NOM
ENVOI=$RACINE/envoi_v2/$NOM
mkdir -p "$SORTIE" "$ENVOI"

envoyer() {
  # pertes, config, résultats d'évaluation, exemples, journaux : tout sauf les poids
  rsync -a --delete --exclude '*.pt' --exclude '*.pt.tmp' "$SORTIE/" "$ENVOI/"
  ls -l "$SORTIE" > "$ENVOI/points.txt"
  date > "$ENVOI/derniere_copie.txt"
  # le dépôt HF est la seule fenêtre sur le calcul depuis l'extérieur : on y pousse le journal et les pertes
  # sans dépendre de quiconque. Un échec réseau ne doit pas arrêter l'entraînement, d'où le `|| true`.
  for f in entrainement.log pertes_pas.csv derniere_copie.txt; do
    [ -f "$ENVOI/$f" ] && /data1/mcolin006/conda/bin/conda run -n odeur \
      hf upload Melissa0/odeur-musique-suivi "$ENVOI/$f" "resultats/v2/$NOM/$f" --repo-type dataset \
      > /dev/null 2>&1 || true
  done
}

attendre() {
  # on dort par tranches d'une minute plutôt que d'un bloc de plusieurs heures, pour deux raisons : voir vite
  # la mort de l'entraîneur, et envoyer le suivi toutes les 30 tranches. Sans ce second envoi, le dépôt HF
  # resterait figé entre deux évaluations, soit des heures, et le premier envoi tombe avant que l'entraîneur
  # ait écrit quoi que ce soit.
  fin=$((SECONDS + $1))
  n=0
  while [ $SECONDS -lt $fin ] && tourne; do
    sleep 60
    n=$((n + 1))
    [ $((n % 30)) -eq 0 ] && envoyer
  done
}

tourne() {
  kill -0 "${ENTRAINEUR:-0}" 2>/dev/null || pgrep -f "entrainer.py --sortie $SORTIE" > /dev/null
}

evaluer() {
  # l'évaluation tourne à côté de l'entraînement, sur la carte 0 seulement (MusicGen s'entraîne sur la 1).
  # Si elle manque de mémoire, elle échoue seule : l'entraînement n'est pas touché, et le journal le dit.
  if [ -f "$SORTIE/dernier.pt" ]; then
    echo "=== évaluation du dernier point ($(date +%H:%M))"
    CUDA_VISIBLE_DEVICES=0 $PY evaluer.py --modele "$SORTIE" --point dernier.pt \
        >> "$SORTIE/evaluation.log" 2>&1
    envoyer
  fi
}

if [ "$HEURES" = "0" ]; then
  evaluer
  exit 0
fi

if pgrep -f "entrainer.py --sortie $SORTIE" > /dev/null; then
  echo "entraînement déjà en cours, on se contente de suivre"
else
  echo "=== entraînement (reprise automatique s'il y a un dernier.pt)"
  # L'entraînement dure des jours sans surveillance : une sortie non nulle (mémoire, plantage) est relancée
  # toute seule, et entrainer.py repart du dernier point — en refusant de reprendre sur un point abîmé.
  (
    for essai in $(seq 1 50); do
      $PY entrainer.py --sortie "$SORTIE" --gpu_musicgen 1 \
          --n_mus 24 --n_mol 8 --n_parf 16 --n_mush 8 \
          --epoques "$EPOQUES" --minutes 20 --trace 50 \
          >> "$SORTIE/entrainement.log" 2>&1
      code=$?
      # 0 = fini ; 3 = point de sauvegarde abîmé, relancer n'y changerait rien et masquerait l'arrêt
      if [ $code -eq 0 ] || [ $code -eq 3 ]; then break; fi
      echo "=== arrêt imprévu (code $code), relance $essai dans 2 min ($(date))" >> "$SORTIE/entrainement.log"
      sleep 120
    done
  ) &
  ENTRAINEUR=$!
fi

# suivi : on évalue le dernier point de temps en temps, pour avoir toujours quelque chose de montrable
while tourne; do
  envoyer
  attendre $((HEURES * 3600))
  evaluer
done
evaluer
echo "=== fini, résultats dans $ENVOI"
