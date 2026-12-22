#!/bin/bash
# Attend la fin de lance.sh (audio -> concat -> texte), lance verifie.py, puis écrit features/PRET si tout est bon.
#   setsid nohup bash fin.sh > /dev/null 2>&1 < /dev/null &
cd /data1/mcolin006/odeur-musique/code/features
export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
F=/data1/mcolin006/odeur-musique/features
while pgrep -u mcolin006 -f "bash lance.sh" > /dev/null; do sleep 60; done
if nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python verifie.py > $F/logs/verifie.log 2>&1; then
    touch $F/PRET
fi
