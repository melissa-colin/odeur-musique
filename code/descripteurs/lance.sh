PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n desc python -u"
$PY audio_desc.py mesz > ../../resultats/descripteurs/audio_desc_mesz.log 2>&1
$PY audio_desc.py pubs > ../../resultats/descripteurs/audio_desc_pubs.log 2>&1
$PY audio_desc.py demo --minutes 45 > ../../resultats/descripteurs/audio_desc_demo.log 2>&1
echo FINI >> ../../resultats/descripteurs/audio_desc_demo.log
