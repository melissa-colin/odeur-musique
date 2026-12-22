#!/usr/bin/env bash
# paires, recherche YouTube, téléchargement des extraits (un seul fil, pauses), puis CLAP (une carte)
# (chaque étape reprend là où elle s'est arrêtée : recherches et wav déjà faits sont gardés)
cd /data1/mcolin006/odeur-musique/code/pubs
PY="nice -n 19 /data1/mcolin006/conda/bin/conda run --no-capture-output -n odeur python -u"
L=../../data/pubs_parfums
export PATH=/data1/mcolin006/conda/envs/odeur/bin:$PATH
export HF_HOME=/data1/mcolin006/odeur-musique/hf_cache
$PY audio.py paires > $L/paires.log 2>&1
$PY audio.py chercher >> $L/chercher.log 2>&1
$PY audio.py telecharger >> $L/telecharger.log 2>&1
$PY audio.py clap > $L/clap.log 2>&1
