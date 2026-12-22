#!/usr/bin/env bash
# Re-télécharge les extraits MusicCaps manquants (YouTube, 10 s) avec l'env conda `odeur`.
# Doucement : 2 téléchargements à la fois, pauses entre les requêtes (machine et YouTube partagés).
B=/data1/mcolin006/odeur-musique
MC=$B/data/musique/musiccaps
export PATH=/data1/mcolin006/conda/envs/odeur/bin:$PATH
LOG=$B/data/logs/musiccaps.log
echo "$(date +%F_%T) début : $(ls $MC/audio | grep -c '\.wav$') wav" >> $LOG
< $MC/jobs.txt nice -n 19 xargs -P 2 -n 3 sh -c '
  [ -f "$0/$1.wav" ] && exit 0
  yt-dlp -q --no-warnings --cookies $HOME/.secrets/yt_cookies.txt --sleep-requests 1 --sleep-interval 2 \
    -x --audio-format wav --download-sections "*$2-$3" -o "$0/$1.%(ext)s" "https://youtu.be/$1" || echo "$1" >> "$0/../manquants.txt"
' $MC/audio >> $LOG 2>&1
echo "$(date +%F_%T) fin : $(ls $MC/audio | grep -c '\.wav$') wav" >> $LOG
