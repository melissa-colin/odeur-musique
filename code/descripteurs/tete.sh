export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u tete.py > ../../resultats/descripteurs/tete.log 2>&1
echo FINI >> ../../resultats/descripteurs/tete.log
