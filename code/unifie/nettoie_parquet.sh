#!/usr/bin/env bash
# Supprime les parquet JamendoMaxCaps/EMID déjà extraits (catégorie parquet_extrait de NETTOYAGE_chemins.tsv),
# seulement après que ajout_mtg.sh a écrit « MTG AJOUTÉ OK » dans son log. Sinon ne supprime rien.
U=/data1/mcolin006/odeur-musique/unifie
LOG=$U/logs/nettoie_parquet.log
echo "$(date +%F_%T) attente de MTG AJOUTÉ OK" >> $LOG
until grep -qE "MTG AJOUTÉ OK|ÉCHEC" $U/logs/ajout_mtg.log 2>/dev/null; do sleep 300; done
if ! grep -q "MTG AJOUTÉ OK" $U/logs/ajout_mtg.log; then echo "$(date +%F_%T) ajout MTG en échec : rien supprimé" >> $LOG; exit 1; fi
n=$(awk -F"\t" "\$1==\"parquet_extrait\"" $U/NETTOYAGE_chemins.tsv | wc -l)
awk -F"\t" "\$1==\"parquet_extrait\" {print \$2}" $U/NETTOYAGE_chemins.tsv | grep "\.parquet$" | tr "\n" "\0" | xargs -0 rm -f --
echo "$(date +%F_%T) $n parquet extraits supprimés ; $(df -h /data1 | tail -1)" >> $LOG
echo "NETTOYAGE OK" >> $LOG
